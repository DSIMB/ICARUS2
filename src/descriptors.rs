//! What a structure is made of, read from its C-alpha trace alone: the
//! descriptors the null models of the E-values condition on besides length.
//!
//! Only C-alpha coordinates enter, so that a structure has the same
//! descriptors whether it comes from a file with all atoms, a C-alpha model,
//! a database or a consensus model of `icarus msa`. The secondary structure
//! used here is not the one of `prep` (DSSP when the backbone is there): it
//! is the C-alpha rule of TM-align, with constants of its own, so that a
//! change of the other never moves a P-value.

use crate::geom::{dist, V3};

/// Consecutive C-alpha further apart than this (Å) are a chain break (a
/// residue missing or masked in between).
const BREAK: f64 = 4.2;
/// Shortest helix and strand counted as an element (residues).
const MIN_HELIX: usize = 4;
const MIN_STRAND: usize = 3;

/// Descriptors of one structure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Descriptors {
    /// Residues.
    pub len: usize,
    /// Share of the residues in helix.
    pub helix: f64,
    /// Share of the residues in strand.
    pub strand: f64,
    /// Helices and strands per 100 residues.
    pub elements: f64,
    /// Share of the residues in the longest helix.
    pub long_helix: f64,
    /// ln of the radius of gyration over 2.2 L^0.38 (0: as compact as a
    /// globular protein of this length).
    pub compact: f64,
    /// Chain breaks per 100 residues.
    pub breaks: f64,
}

/// 'H', 'E' or ' ' per residue by the distances between C-alpha i-2 .. i+2
/// (TM-align's rule).
fn states(ca: &[V3]) -> Vec<u8> {
    let n = ca.len();
    let mut ss = vec![b' '; n];
    for i in 2..n.saturating_sub(2) {
        let d13 = dist(&ca[i - 2], &ca[i]);
        let d14 = dist(&ca[i - 2], &ca[i + 1]);
        let d15 = dist(&ca[i - 2], &ca[i + 2]);
        let d24 = dist(&ca[i - 1], &ca[i + 1]);
        let d25 = dist(&ca[i - 1], &ca[i + 2]);
        let d35 = dist(&ca[i], &ca[i + 2]);
        let near = |d: f64, to: f64, by: f64| (d - to).abs() < by;
        if near(d15, 6.37, 2.1)
            && near(d14, 5.18, 2.1)
            && near(d25, 5.18, 2.1)
            && near(d13, 5.45, 2.1)
            && near(d24, 5.45, 2.1)
            && near(d35, 5.45, 2.1)
        {
            ss[i] = b'H';
        } else if near(d15, 13.0, 1.42)
            && near(d14, 10.4, 1.42)
            && near(d25, 10.4, 1.42)
            && near(d13, 6.1, 1.42)
            && near(d24, 6.1, 1.42)
            && near(d35, 6.1, 1.42)
        {
            ss[i] = b'E';
        }
    }
    ss
}

impl Descriptors {
    pub fn of(ca: &[V3]) -> Self {
        let n = ca.len();
        if n == 0 {
            return Self {
                len: 0,
                helix: 0.0,
                strand: 0.0,
                elements: 0.0,
                long_helix: 0.0,
                compact: 0.0,
                breaks: 0.0,
            };
        }
        let ss = states(ca);
        let l = n as f64;
        let count = |c: u8| ss.iter().filter(|&&x| x == c).count() as f64;
        // runs of one state
        let (mut elements, mut longest) = (0usize, 0usize);
        let mut i = 0;
        while i < n {
            let mut j = i;
            while j < n && ss[j] == ss[i] {
                j += 1;
            }
            let run = j - i;
            match ss[i] {
                b'H' if run >= MIN_HELIX => {
                    elements += 1;
                    longest = longest.max(run);
                }
                b'E' if run >= MIN_STRAND => elements += 1,
                _ => {}
            }
            i = j;
        }
        let mut center = [0.0; 3];
        for c in ca {
            for k in 0..3 {
                center[k] += c[k] / l;
            }
        }
        let rg = (ca
            .iter()
            .map(|c| (0..3).map(|k| (c[k] - center[k]).powi(2)).sum::<f64>())
            .sum::<f64>()
            / l)
            .sqrt();
        let breaks = ca.windows(2).filter(|w| dist(&w[0], &w[1]) > BREAK).count() as f64;
        Self {
            len: n,
            helix: count(b'H') / l,
            strand: count(b'E') / l,
            elements: 100.0 * elements as f64 / l,
            long_helix: longest as f64 / l,
            compact: (rg.max(1e-3) / (2.2 * l.powf(0.38))).ln(),
            breaks: 100.0 * breaks / l,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An ideal alpha helix: 1.5 Å rise, 100 degrees per residue, radius 2.3 Å.
    fn helix(n: usize) -> Vec<V3> {
        (0..n)
            .map(|i| {
                let a = (i as f64) * 100f64.to_radians();
                [2.3 * a.cos(), 2.3 * a.sin(), 1.5 * i as f64]
            })
            .collect()
    }

    /// A straight strand: 3.3 Å per residue, zigzag of 1 Å.
    fn strand(n: usize, shift: f64) -> Vec<V3> {
        (0..n)
            .map(|i| [shift, if i % 2 == 0 { 1.0 } else { -1.0 }, 3.3 * i as f64])
            .collect()
    }

    #[test]
    fn a_helix_is_one_long_element() {
        let d = Descriptors::of(&helix(40));
        assert_eq!(d.len, 40);
        assert!(d.helix > 0.85 && d.strand == 0.0, "{d:?}");
        assert!((d.elements - 2.5).abs() < 1e-9, "{d:?}");
        assert!(d.long_helix > 0.85, "{d:?}");
        // a rod is far from compact
        assert!(d.compact > 0.5, "{d:?}");
        assert_eq!(d.breaks, 0.0);
    }

    #[test]
    fn strands_and_breaks_are_counted() {
        let mut ca = strand(12, 0.0);
        // a second strand, 30 Å away: one chain break between the two
        ca.extend(strand(12, 30.0));
        let d = Descriptors::of(&ca);
        assert!(d.strand > 0.5 && d.helix == 0.0, "{d:?}");
        assert!((d.elements - 100.0 * 2.0 / 24.0).abs() < 1e-9, "{d:?}");
        assert!((d.breaks - 100.0 / 24.0).abs() < 1e-9, "{d:?}");
        assert_eq!(d.long_helix, 0.0);
    }

    #[test]
    fn short_and_empty_traces() {
        let d = Descriptors::of(&[]);
        assert_eq!(d.len, 0);
        let d = Descriptors::of(&helix(3));
        assert_eq!((d.helix, d.strand, d.elements), (0.0, 0.0, 0.0));
        assert!(d.compact.is_finite());
    }
}
