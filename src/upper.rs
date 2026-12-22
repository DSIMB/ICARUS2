//! The tree above the families (steps 5 and 6 of `crate::tree`), made compact: the same merges, heights and node
//! numbers as `tree::build_from` (the definition), with what grows with the pairs held in files or sorted arrays.
//!
//! - The pairs of families (from the measured pairs between two families and from the representatives' candidates)
//!   are sorted into a key file (`KeySorter`), never held as a vector and a hash set.
//! - The pairs of representatives to align are listed from that file in one pass (`Upper::to_align`), instead of a
//!   first run of the whole linkage.
//! - The linkage keeps, for each cluster, its links as an array sorted by the other cluster (20 bytes a link, each
//!   pair of clusters twice) instead of a hash map; a link to a cluster merged since is left in place and skipped,
//!   and a full array is rid of such links before it grows (by a quarter). The heap holds 16 bytes an entry and is
//!   rebuilt (the old one freed first) when it holds more than 1.5 times the live pairs.
//!
//! Why it is the same: every value is computed by the same operations on the same operands (a link's sum and weight
//! start as `0.0 + s * w` and `0.0 + w`; a merged link is `s + s2`, or `s + floor * wf`); the heap holds the same
//! entries `(mean, first node, second node)` (a live pair of clusters has one entry, pushed when the younger of the
//! two was made, and its sums never change afterwards), so its valid entries come out in the same order whatever the
//! stale ones; the joins at the floor at the end are those of `Agglo::finish`.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::path::Path;

use anyhow::{ensure, Result};

use crate::families::{KeyFile, KeySorter, PairFile};
use crate::tree::{BuildStats, Families, Key, Merge};

/// Stale entries the heap may hold beyond one and a half times its live pairs before it is rebuilt.
const HEAP_SLACK: u64 = 1 << 20;

/// A link from one cluster to another: the other cluster, the sum of scores x weights and the weight.
#[derive(Clone, Copy)]
#[repr(C, packed(4))]
struct Link {
    y: u32,
    s: f64,
    w: f64,
}

/// The pair key of two structures (the smaller in the high half), as the build's files hold it.
fn key(u: u32, v: u32) -> u64 {
    ((u.min(v) as u64) << 32) | u.max(v) as u64
}

/// What the tree above the families reads: the pairs of families (a key file of `Families::family_key`, increasing)
/// and the log-odds of the measured pairs of two representatives (pair keys, increasing).
pub struct Upper {
    pub family_pairs: KeyFile,
    known: Vec<(u64, f64)>,
}

impl Upper {
    /// From the measured pairs `pf` and the representatives' candidates (pair keys given to the callback, in any
    /// order, repeats allowed), the pairs of families sorted into `path` (`at_once` keys in memory at a time).
    pub fn prepare(
        fam: &Families,
        pf: &PairFile,
        rep_candidates: &mut dyn FnMut(&mut dyn FnMut(u64) -> Result<()>) -> Result<()>,
        path: &Path,
        at_once: usize,
    ) -> Result<Upper> {
        let n = fam.of.len();
        let mut is_rep = vec![false; n];
        for &r in fam.rep.values() {
            is_rep[r as usize] = true;
        }
        let mut sorter = KeySorter::new(path, at_once);
        let mut known: Vec<(u64, f64)> = Vec::new();
        pf.scan(|p| {
            if fam.of[p.a as usize] != fam.of[p.b as usize] {
                sorter.push(fam.family_key(p.a, p.b))?;
                if is_rep[p.a as usize] && is_rep[p.b as usize] {
                    known.push((key(p.a, p.b), p.s));
                }
            }
            Ok(())
        })?;
        drop(is_rep);
        rep_candidates(&mut |k| {
            let (x, y) = ((k >> 32) as u32, (k & 0xffff_ffff) as u32);
            ensure!(
                (x as usize) < n && (y as usize) < n,
                "a candidate pair of structures {x} and {y} in a database of {n}"
            );
            if fam.of[x as usize] != fam.of[y as usize] {
                sorter.push(fam.family_key(x, y))?;
            }
            Ok(())
        })?;
        let family_pairs = sorter.finish()?;
        // (the measured pairs come in increasing order: so does `known`)
        known.shrink_to_fit();
        Ok(Upper {
            family_pairs,
            known,
        })
    }

    fn known(&self, x: u32, y: u32) -> Option<f64> {
        self.known
            .binary_search_by_key(&key(x, y), |e| e.0)
            .ok()
            .map(|i| self.known[i].1)
    }

    /// Each pair of representatives whose families are compared and that was not measured, in the order of the
    /// pairs of families (the order `tree::build_from` asks them in); returns how many.
    pub fn to_align(
        &self,
        fam: &Families,
        mut f: impl FnMut(u32, u32) -> Result<()>,
    ) -> Result<u64> {
        let base = fam.nodes() as u64;
        let mut asked = 0u64;
        self.family_pairs.scan(|k| {
            let (x, y) = (fam.rep[&((k / base) as u32)], fam.rep[&((k % base) as u32)]);
            if self.known(x, y).is_none() {
                asked += 1;
                f(x, y)?;
            }
            Ok(())
        })?;
        Ok(asked)
    }

    /// The tree: the family merges, then average linkage over the families, then the joins at the floor (the value
    /// `tree::build_from` returns). `score`: the log-odds of a pair of representatives that was not measured (the
    /// pairs `to_align` listed; None: counted as the floor). `measured`: the number of measured pairs (report).
    /// Returns the merges, the numbers of the build and the pairs without a score.
    pub fn build(
        self,
        floor: f64,
        fam: &Families,
        measured: usize,
        score: &mut dyn FnMut(u32, u32) -> Option<f64>,
    ) -> Result<(Vec<Merge>, BuildStats, usize)> {
        self.build_with(floor, fam, measured, score, HEAP_SLACK)
    }

    /// `build`, the heap rebuilt when it holds more than 1.5 times the live pairs plus `heap_slack` entries.
    fn build_with(
        self,
        floor: f64,
        fam: &Families,
        measured: usize,
        score: &mut dyn FnMut(u32, u32) -> Option<f64>,
        heap_slack: u64,
    ) -> Result<(Vec<Merge>, BuildStats, usize)> {
        let n = fam.of.len();
        let nodes = fam.nodes();
        let base = nodes as u64;
        let total = nodes + fam.roots.len().saturating_sub(1);
        let mut size: Vec<u64> = Vec::with_capacity(total);
        size.extend_from_slice(fam.sizes());
        let mut root = vec![false; nodes];
        root.reserve_exact(total - nodes);
        for &r in &fam.roots {
            root[r as usize] = true;
        }
        // the links, both ways, each array in increasing order of the other cluster (the pairs of families come in
        // increasing (first, second) order)
        let mut deg = vec![0u32; nodes];
        self.family_pairs.scan(|k| {
            deg[(k / base) as usize] += 1;
            deg[(k % base) as usize] += 1;
            Ok(())
        })?;
        let mut adj: Vec<Vec<Link>> = Vec::with_capacity(total);
        for &d in &deg {
            adj.push(Vec::with_capacity(d as usize));
        }
        let (mut asked, mut missing) = (0usize, 0usize);
        self.family_pairs.scan(|k| {
            let (fa, fb) = ((k / base) as u32, (k % base) as u32);
            let (x, y) = (fam.rep[&fa], fam.rep[&fb]);
            let s = match self.known(x, y) {
                Some(s) => s,
                None => {
                    asked += 1;
                    score(x, y).unwrap_or_else(|| {
                        missing += 1;
                        floor
                    })
                }
            };
            let w = (size[fa as usize] * size[fb as usize]) as f64;
            let (ls, lw) = (0.0 + s * w, 0.0 + w);
            adj[fa as usize].push(Link {
                y: fb,
                s: ls,
                w: lw,
            });
            adj[fb as usize].push(Link {
                y: fa,
                s: ls,
                w: lw,
            });
            Ok(())
        })?;
        let family_pairs = self.family_pairs.count as usize;
        drop(self.known);
        let mut live = deg;
        let mut live_pairs: u64 = family_pairs as u64;
        let mean = |s: f64, w: f64| Key(-s / w + 0.0);
        let entries = |adj: &[Vec<Link>], root: &[bool]| -> Vec<Reverse<(Key, u32, u32)>> {
            let mut v = Vec::new();
            for (a, l) in adj.iter().enumerate() {
                if !root[a] {
                    continue;
                }
                for e in l {
                    let (y, s, w) = (e.y, e.s, e.w);
                    if (a as u32) < y && root[y as usize] {
                        v.push(Reverse((mean(s, w), a as u32, y)));
                    }
                }
            }
            v
        };
        let mut heap = BinaryHeap::from(entries(&adj, &root));
        let mut merges: Vec<Merge> = fam.merges().to_vec();
        while let Some(Reverse((Key(m), a, b))) = heap.pop() {
            if !root[a as usize] || !root[b as usize] {
                continue;
            }
            if -m < floor {
                break;
            }
            let c = adj.len() as u32;
            let (na, nb) = (size[a as usize], size[b as usize]);
            merges.push(Merge {
                a,
                b,
                height: -m,
                size: na + nb,
            });
            root[a as usize] = false;
            root[b as usize] = false;
            let ma = std::mem::take(&mut adj[a as usize]);
            let mb = std::mem::take(&mut adj[b as usize]);
            live_pairs -= (live[a as usize] + live[b as usize] - 1) as u64;
            // the merged links, in increasing order of the other cluster, as `Agglo::run` makes them; a cluster
            // linked to both loses two live links and gains one, linked to one keeps its count
            let mut mc: Vec<Link> =
                Vec::with_capacity(live[a as usize].max(live[b as usize]) as usize);
            let (mut i, mut j) = (0usize, 0usize);
            loop {
                while i < ma.len() && !root[ma[i].y as usize] {
                    i += 1;
                }
                while j < mb.len() && !root[mb[j].y as usize] {
                    j += 1;
                }
                let (x, z) = (ma.get(i).copied(), mb.get(j).copied());
                let (xy, zy) = (x.map(|l| l.y), z.map(|l| l.y));
                match (x, z) {
                    (None, None) => break,
                    (Some(x), Some(z)) if xy == zy => {
                        let (s, w, s2, w2) = (x.s, x.w, z.s, z.w);
                        mc.push(Link {
                            y: x.y,
                            s: s + s2,
                            w: w + w2,
                        });
                        live[x.y as usize] -= 1;
                        i += 1;
                        j += 1;
                    }
                    (Some(x), _) if zy.is_none_or(|zy| xy.expect("x") < zy) => {
                        let wf = (nb * size[x.y as usize]) as f64;
                        let (s, w) = (x.s, x.w);
                        mc.push(Link {
                            y: x.y,
                            s: s + floor * wf,
                            w: w + wf,
                        });
                        i += 1;
                    }
                    (_, Some(z)) => {
                        let wf = (na * size[z.y as usize]) as f64;
                        let (s, w) = (z.s, z.w);
                        mc.push(Link {
                            y: z.y,
                            s: s + floor * wf,
                            w: w + wf,
                        });
                        j += 1;
                    }
                    (Some(_), None) => unreachable!("handled above"),
                }
            }
            drop(ma);
            drop(mb);
            size.push(na + nb);
            root.push(true);
            for e in &mc {
                let (x, s, w) = (e.y as usize, e.s, e.w);
                // (a full array is first rid of its dead links, then grown by a quarter, not doubled)
                let lx = &mut adj[x];
                if lx.len() == lx.capacity() {
                    lx.retain(|l| root[l.y as usize]);
                    let more = lx.len() / 4 + 4;
                    lx.reserve_exact(more);
                }
                lx.push(Link { y: c, s, w });
                heap.push(Reverse((mean(s, w), x as u32, c)));
            }
            live.push(mc.len() as u32);
            live_pairs += mc.len() as u64;
            adj.push(mc);
            // (the heap is rebuilt when most of its entries are stale)
            if heap.len() as u64 > live_pairs + live_pairs / 2 + heap_slack {
                drop(std::mem::take(&mut heap));
                heap = BinaryHeap::from(entries(&adj, &root));
            }
        }
        // what is left joins at the floor, the largest first (`Agglo::finish`)
        let mut roots: Vec<u32> = (0..adj.len() as u32)
            .filter(|&r| root[r as usize])
            .collect();
        roots.sort_by(|&x, &y| size[y as usize].cmp(&size[x as usize]).then(x.cmp(&y)));
        let mut rest: std::collections::VecDeque<u32> = roots.into();
        let mut next = adj.len() as u32;
        drop(adj);
        while rest.len() > 1 {
            let a = rest.pop_front().expect("two roots");
            let b = rest.pop_front().expect("two roots");
            let s = size[a as usize] + size[b as usize];
            merges.push(Merge {
                a,
                b,
                height: floor,
                size: s,
            });
            size.push(s);
            rest.push_front(next);
            next += 1;
        }
        let sizes: Vec<u64> = fam.roots.iter().map(|&r| fam.sizes()[r as usize]).collect();
        let stats = BuildStats {
            structures: n,
            measured_pairs: measured,
            families: fam.roots.len(),
            families_of_one: sizes.iter().filter(|&&s| s == 1).count(),
            largest_family: sizes.iter().copied().max().unwrap_or(0) as usize,
            family_pairs,
            new_alignments: asked,
        };
        Ok((merges, stats, missing))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::PairWriter;
    use crate::tree::{self, Pair};

    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut x = seed;
        move || {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
    }

    /// A random build: measured pairs (scores on a grid, many ties), families, representatives' candidates, and a
    /// score for some of the pairs of representatives that were not measured.
    fn case(n: u32, per: u32, seed: u64, grid: f64) {
        let mut next = rng(seed);
        let mut m = std::collections::BTreeMap::new();
        for a in 0..n {
            for _ in 0..per {
                let b = (next() % n as u64) as u32;
                if a != b {
                    let s = -12.0 + (next() % 1_000_000) as f64 / 1e6 * 28.0;
                    let s = ((s / grid).round() * grid * 1000.0).round() / 1000.0;
                    let d = [0.3, 0.5, 0.7, 0.9][(next() % 4) as usize];
                    m.insert(key(a, b), (s, d));
                }
            }
        }
        let pairs: Vec<Pair> = m
            .iter()
            .map(|(&k, &(s, d))| Pair {
                a: (k >> 32) as u32,
                b: (k & 0xffff_ffff) as u32,
                s,
                described: d,
            })
            .collect();
        let floor = -7.25;
        let fam = tree::families(n as usize, &pairs, floor);
        let mut reps: Vec<u32> = fam.rep.values().copied().collect();
        reps.sort_unstable();
        let mut rep_pairs = Vec::new();
        for &r in &reps {
            for _ in 0..3 {
                let o = reps[(next() % reps.len() as u64) as usize];
                if o != r {
                    rep_pairs.push((r, o));
                }
            }
        }
        let scored = |x: u32, y: u32| -> Option<f64> {
            let h = key(x, y).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
            (!h.is_multiple_of(7))
                .then(|| ((h % 30_000) as f64 / 1000.0 - 15.0 * grid.min(1.0)).round())
        };
        let mut want_ask = Vec::new();
        let (want, wst) = tree::build_from(
            n as usize,
            floor,
            &fam,
            &rep_pairs,
            pairs
                .iter()
                .filter(|p| fam.of[p.a as usize] != fam.of[p.b as usize])
                .map(|p| fam.family_key(p.a, p.b))
                .collect(),
            &pairs
                .iter()
                .map(|p| (tree::pair_key(n as usize, p.a, p.b), p.s))
                .collect(),
            pairs.len(),
            &mut |ask: &[(u32, u32)]| {
                want_ask = ask.to_vec();
                ask.iter()
                    .map(|&(x, y)| scored(x, y).unwrap_or(floor))
                    .collect()
            },
        );
        let d = tempfile::tempdir().unwrap();
        let mut w = PairWriter::create(&d.path().join("p")).unwrap();
        for p in &pairs {
            w.push(p).unwrap();
        }
        let pf = w.finish().unwrap();
        for (at_once, slack) in [(3, 0), (1 << 20, HEAP_SLACK)] {
            let up = Upper::prepare(
                &fam,
                &pf,
                &mut |f| {
                    for &(x, y) in &rep_pairs {
                        f(key(x, y))?;
                    }
                    Ok(())
                },
                &d.path().join("fk"),
                at_once,
            )
            .unwrap();
            let mut ask = Vec::new();
            up.to_align(&fam, |x, y| {
                ask.push((x, y));
                Ok(())
            })
            .unwrap();
            assert_eq!(ask, want_ask);
            let (got, st, _) = up
                .build_with(floor, &fam, pairs.len(), &mut |x, y| scored(x, y), slack)
                .unwrap();
            assert_eq!(got.len(), want.len());
            for (x, y) in got.iter().zip(&want) {
                assert_eq!((x.a, x.b, x.size), (y.a, y.b, y.size));
                assert_eq!(x.height.to_bits(), y.height.to_bits());
            }
            assert_eq!(
                (st.family_pairs, st.new_alignments, st.families),
                (wst.family_pairs, wst.new_alignments, wst.families)
            );
        }
    }

    #[test]
    fn the_compact_tree_equals_the_definition() {
        for seed in 0..10u64 {
            for grid in [1.0, 0.5, 0.001] {
                case(250 + 31 * seed as u32, 3, seed, grid);
            }
        }
    }
}
