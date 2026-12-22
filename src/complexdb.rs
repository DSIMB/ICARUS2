//! Databases of complexes (`icarus createdb --complexes`) and their search (`icarus multimer QUERY DATABASE`).
//!
//! A database of complexes is an ordinary database (`.icdb`) whose structures are the chains of the complexes,
//! one complex after the other, each chain named `<complex>:<chain>`, with a table of the complexes next to it
//! (`X.icdb` -> `X.icm`, JSON): for every complex its name, its first chain in the database and, for each of its
//! chains, the chain of the complex it is a copy of (same sequence, the same structure within
//! `multimer::SAME_CHAIN_RMSD` once superposed). A copy keeps its own record (its own coordinates), with the
//! secondary structure and the Protein Units of the chain it copies; it holds no hash of its own in the
//! prefilter index (`prefilter::build`): it is found through that chain.
//!
//! A search asks ICARUS's prefilter (`prefilter`, constellation hashing) about each distinct chain of the query,
//! adds up, for every complex of the database, the best score each query chain gets on one of its chains
//! (`candidates`), and aligns the query with the complexes that score most (`multimer::align_complexes`). No
//! other program is involved.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::constellation::Cand;
use crate::db;
use crate::multimer::Complex;
use crate::prefilter::{DbId, Index};

/// Between the name of a complex and that of a chain in the name of a database structure.
pub const CHAIN_SEP: char = ':';

/// One complex of a database.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub name: String,
    /// Its first chain: a structure of the database (they follow each other).
    pub first: u32,
    /// Residues of all its chains.
    pub residues: u32,
    /// For each chain, the chain of the complex it is a copy of (its own number when it is none's).
    pub copy_of: Vec<u16>,
}

impl Entry {
    pub fn chains(&self) -> usize {
        self.copy_of.len()
    }
}

/// The complexes of a database, in the order of the database.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Table {
    /// The version of ICARUS that wrote the table.
    pub icarus: String,
    /// The database the table describes (a changed database is refused).
    pub db: DbId,
    pub complexes: Vec<Entry>,
}

impl Table {
    /// The table next to a database: `X.icdb` -> `X.icm` (any other name: the name + `.icm`).
    pub fn path(db: &Path) -> PathBuf {
        match db.extension() {
            Some(e) if e == "icdb" => db.with_extension("icm"),
            _ => {
                let mut s = db.as_os_str().to_owned();
                s.push(".icm");
                PathBuf::from(s)
            }
        }
    }

    /// The table of the database `db`; an error says how to make one when there is none.
    pub fn read(db: &Path) -> Result<Table> {
        let p = Self::path(db);
        anyhow::ensure!(
            p.exists(),
            "{} is not a database of complexes (no table {} next to it): make one with `icarus createdb --complexes`",
            db.display(),
            p.display()
        );
        let text =
            std::fs::read_to_string(&p).with_context(|| format!("cannot read {}", p.display()))?;
        let t: Table = serde_json::from_str(&text)
            .with_context(|| format!("{}: not a table of complexes", p.display()))?;
        anyhow::ensure!(
            t.db == DbId::of(db)?,
            "{} does not describe {} (the database changed since, or the table was left by an earlier database of \
             that name): remove the table, or make the database again with `icarus createdb` (with --complexes for \
             a database of complexes)",
            p.display(),
            db.display()
        );
        let chains: usize = t.complexes.iter().map(Entry::chains).sum();
        anyhow::ensure!(
            chains as u64 == t.db.count,
            "{}: {} chains listed for a database of {} structures",
            p.display(),
            chains,
            t.db.count
        );
        Ok(t)
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        let f = std::fs::File::create(path)
            .with_context(|| format!("cannot create {}", path.display()))?;
        serde_json::to_writer(std::io::BufWriter::new(f), self)
            .with_context(|| format!("cannot write {}", path.display()))
    }

    /// For every structure (chain) of the database, its complex.
    pub fn complex_of(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.db.count as usize);
        for (c, e) in self.complexes.iter().enumerate() {
            out.extend(std::iter::repeat_n(c as u32, e.chains()));
        }
        out
    }

    /// For every structure (chain) of the database, whether it is a copy of an earlier chain of its complex.
    pub fn is_copy(&self) -> Vec<bool> {
        self.complexes
            .iter()
            .flat_map(|e| e.copy_of.iter().enumerate().map(|(k, &r)| r as usize != k))
            .collect()
    }
}

/// The complexes of a database most like a query, from what the prefilter found for each distinct chain of the
/// query: `hits[c]`, the structures (chains) of the database most like query chain `c`, and `weight[c]`, the
/// chains of the query that are `c` or its copies. A complex scores, for every query chain, the best score that
/// chain gets on one of its chains, times the weight; the `n` complexes that score most are returned, best first
/// (ties: the order of the database).
pub fn candidates(
    hits: &[Vec<Cand>],
    weight: &[f64],
    complex_of: &[u32],
    n: usize,
) -> Vec<(u32, f64)> {
    let mut total: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();
    let mut best: std::collections::HashMap<u32, f32> = std::collections::HashMap::new();
    for (h, &w) in hits.iter().zip(weight) {
        best.clear();
        for c in h {
            let x = complex_of[c.model as usize];
            let e = best.entry(x).or_insert(0.0);
            if c.score > *e {
                *e = c.score;
            }
        }
        for (&x, &s) in &best {
            *total.entry(x).or_insert(0.0) += w * f64::from(s);
        }
    }
    let mut out: Vec<(u32, f64)> = total.into_iter().collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    out.truncate(n);
    out
}

/// One complex of a database, read through the index of the database (where each structure lies).
pub fn load(db: &Path, ix: &Index, e: &Entry) -> Result<Complex> {
    let spans: Vec<(u64, u64)> = (e.first..e.first + e.chains() as u32)
        .map(|m| ix.span(m))
        .collect::<Result<_>>()?;
    Ok(Complex::from_prepared(
        e.name.clone(),
        db::read_at(db, &spans)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_complex_scores_the_best_chain_of_each_query_chain() {
        // 3 complexes: structures 0-1, 2, 3-5
        let complex_of = [0, 0, 1, 2, 2, 2];
        let hit = |model: u32, score: f32| Cand::new(score, model);
        // query chain 0 (twice in the query): complex 0 through two of its chains (the best counts), complex 2
        // query chain 1: complex 1, complex 2
        let hits = vec![
            vec![hit(0, 10.0), hit(1, 4.0), hit(4, 6.0)],
            vec![hit(2, 30.0), hit(5, 9.0)],
        ];
        let got = candidates(&hits, &[2.0, 1.0], &complex_of, 10);
        assert_eq!(got, vec![(1, 30.0), (2, 21.0), (0, 20.0)]);
        assert_eq!(candidates(&hits, &[2.0, 1.0], &complex_of, 2).len(), 2);
    }

    #[test]
    fn the_table_tells_copies_and_complexes() {
        let t = Table {
            icarus: "x".into(),
            db: DbId {
                size: 0,
                count: 5,
                content_hash: 0,
            },
            complexes: vec![
                Entry {
                    name: "a".into(),
                    first: 0,
                    residues: 30,
                    copy_of: vec![0, 0, 2],
                },
                Entry {
                    name: "b".into(),
                    first: 3,
                    residues: 20,
                    copy_of: vec![0, 1],
                },
            ],
        };
        assert_eq!(t.complex_of(), vec![0, 0, 0, 1, 1]);
        assert_eq!(t.is_copy(), vec![false, true, false, false, false]);
        assert_eq!(Table::path(Path::new("x/y.icdb")), PathBuf::from("x/y.icm"));
    }
}
