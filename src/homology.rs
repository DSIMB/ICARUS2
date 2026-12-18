//! The probability that two structures are homologous (columns `prob` and `prob_logodds`).
//!
//! The E-value says how often unrelated structures would score as high; the probability says how likely this
//! pair is to be homologous, from 34 features of its alignment read together (`output::homology_features`): 17 on
//! the whole alignment (the two P-values of the null model, the TM-scores, sequence identity, the coverage of each
//! structure, their lengths, how close the aligned pairs lie, the number of bodies and of insertions), 6 on the 3D
//! contacts the alignment keeps (three bands of sequence separation), 3 on how many spatial neighbours of an aligned
//! residue are aligned too, and 8 "Russian-doll" features read against the smaller structure (TM-scores normalised
//! by the shorter chain, the flexible gain, the share of the smaller structure's contacts kept, the density of
//! medium- and long-range contacts in the aligned core; `fold_inputs`). Each feature enters through a natural cubic
//! spline (`homology_coef`, fitted on a curated pool of 19,574 experimental domains free of SCOPe40 domains and
//! 40 % sequence relatives, in global mode).
//!
//! Two regimes. A strict head (the first 26 features) gives s_strict; two heads on all 34 give the
//! log-odds of a fold analog and of a homolog, combined as s_fold = ln(e^analog + e^homolog). A logistic weight
//! w = sigmoid(-(s_strict + 2.0) / 0.6) moves from the strict head (confident pairs) to the two heads (twilight
//! zone): s = s_strict + w (min(s_fold - 1.2, s_strict + 1.8) - s_strict). In the twilight zone the order of `prob`
//! therefore also ranks same-fold analogs above pairs of other folds.
//!
//! Two limits on what the models may read. (1) A contact needs two aligned residues six or more apart
//! along the chain in both structures, so an alignment too small to hold such a pair can keep no contact whatever its
//! structures are like: the gate does not read that as the absence of contacts (`gate`, `contact_counts`), or a
//! peptide of 5 residues would open it against every protein and be ranked by the sequence model alone. (2) The
//! quantities that say how much data a pair has (the length of the shorter structure, and for the sequence model the
//! number of aligned pairs) are not read below the smallest value the model was fitted on, the 0.5 % point of its
//! training pairs that is the first knot of their splines (`within_fit`): below it the splines continue as straight
//! lines, and a line fitted on structures of 30 residues and more rises steeply towards 5 residues (the sequence model
//! gave such pairs a probability of 0.2 to 0.5, an E-value of several hundred notwithstanding). A pair smaller than
//! anything the model has seen is read as the smallest it has seen. The upper ends and the longer length are left
//! as they were: nothing shows the straight tails there do harm, and two small domains are a legitimate pair.
//!
//! The contact gate. Where the alignment keeps almost no 3D contact, a good superposition is easy to
//! come by: two lone helices, or two coiled coils, superpose well whatever their origin, and without the gate such
//! pairs are among the most confident wrong hits on the development domains. A contact is a pair of
//! C-alpha atoms within 8 A, six residues apart or more along the chain; an alignment keeps a contact when two of its
//! aligned pairs are in contact in both structures (`contacts_kept`). With m1 the contacts kept per aligned pair, the
//! gate is g = min(1, max(0, 1 - m1 / 0.05)) (`gate`): 0 for most pairs, 1 where no contact is kept. The log-odds are
//! then (1 - g) of the feature model's plus g of a sequence model's (`seq_logodds`, `homology_seq_coef`), which
//! reads the identity only through how unlikely that many identical residues would be by chance for an alignment of
//! that size (`chance_identity`), and was fitted on the development pairs the gate opens for.
//! Where the gate is shut (g = 0) the log-odds are the feature model's. Where it opens the number is not calibrated (the sequence model speaks at its own training share, about half
//! the share of relatives found there), and pairs with no aligned residue get the sequence model at n = 0 (up to about
//! 5 %).

use crate::geom::{dist2, V3};
use crate::homology_coef as c;
use crate::homology_seq_coef as sc;

/// A contact: C-alpha atoms closer than 8 A (squared distance) ...
pub const CONTACT_CUT2: f64 = 64.0;
/// ... and at least this many residues apart along the chain.
pub const CONTACT_SEP: usize = 6;
/// The gate shuts at this many contacts kept per aligned pair.
pub const GATE_END: f64 = 0.05;

/// Background sequence identity of well-superposed pairs (within 5 A) between proteins of
/// different folds, measured on 4,000,000 clean SCOPe40-free training pairs (`homology_seq_coef`):
/// the chance identity of `chance_identity`.
pub use crate::homology_seq_coef::SEQ_P0;

/// Number of features of the model.
pub const N_FEATURES: usize = 34;

/// ln(1e-300): the floor at which the training data read the P-values; never reached in practice (the
/// smallest model P-values of the training pairs are near e^-32).
pub const LN_P_FLOOR: f64 = -690.7755278982137;

/// The basis of one feature: the feature itself, then one column per inner knot (natural cubic spline, linear
/// beyond the outer knots); a feature with fewer than three distinct knots enters linearly.
fn spline(x: f64, k: &[f64], out: &mut [f64]) -> usize {
    if k.len() < 3 {
        out[0] = x;
        return 1;
    }
    let n = k.len();
    let last = k[n - 1];
    let d = |i: usize| ((x - k[i]).max(0.0).powi(3) - (x - last).max(0.0).powi(3)) / (last - k[i]);
    let dk = d(n - 2);
    out[0] = x;
    for i in 0..n - 2 {
        out[i + 1] = d(i) - dk;
    }
    n - 1
}

/// The feature that says how much data a pair has (`short_ln`, the ln of the shorter length), not read below the
/// smallest value the model was fitted on (`within_fit`). The others are evidence (P-values, TM-scores, contacts,
/// identity): beyond the fitted range more is more evidence, and the straight tail of the spline says so.
pub const SIZE_FEATURES: [usize; 1] = [10];

/// `x` with its size features (`SIZE_FEATURES`) raised to the first knot of their splines where they lie below it.
pub fn within_fit(x: &[f64; N_FEATURES]) -> [f64; N_FEATURES] {
    let mut y = *x;
    for &i in SIZE_FEATURES.iter() {
        y[i] = at_least_first_knot(y[i], c::KNOTS[i]);
    }
    y
}

/// `v`, or the first knot where `v` is below it (unchanged for a feature without knots).
fn at_least_first_knot(v: f64, knots: &[f64]) -> f64 {
    match knots.first() {
        Some(&lo) => v.max(lo),
        None => v,
    }
}

/// The log-odds of homology of a pair with features `x` (in the order of `homology_coef::FEATURES`), its size features
/// not read below the fitted range.
pub fn logodds(x: &[f64; N_FEATURES]) -> f64 {
    logodds_raw(&within_fit(x))
}

/// The fitted model on `x` as it stands (the vectors of `homology_coef::TEST_VECTORS` are checked against this one).
pub fn logodds_raw(x: &[f64; N_FEATURES]) -> f64 {
    let mut b = [0.0; c::MU.len()];
    let mut at = 0;
    for (f, k) in x.iter().zip(c::KNOTS.iter()) {
        at += spline(*f, k, &mut b[at..]);
    }
    debug_assert_eq!(at, c::MU.len());

    let mut b_std = [0.0; c::MU.len()];
    for i in 0..at {
        b_std[i] = (b[i] - c::MU[i]) / c::SD[i];
    }

    // Strict head (ordinal model on first 26 features: base + kept + nb)
    let mut s_strict = c::A2_STRICT;
    for i in 0..c::N_COLS_BASE {
        s_strict += b_std[i] * c::BETA_STRICT[i];
    }

    // Twilight Russian-Doll 2-head model (fold analog and homolog on all 34 features)
    let mut ea = c::BETA_ANALOG[0];
    let mut eh = c::BETA_HOMOLOG[0];
    for i in 0..at {
        ea += b_std[i] * c::BETA_ANALOG[i + 1];
        eh += b_std[i] * c::BETA_HOMOLOG[i + 1];
    }

    let min_e = ea.min(eh);
    let max_e = ea.max(eh);
    let s_fold = max_e + (min_e - max_e).exp().ln_1p();

    let z = -(s_strict + 2.0) / 0.6;
    let w_tw = 1.0 / (1.0 + (-z).exp());

    s_strict + w_tw * ((s_fold - 1.2).min(s_strict + 1.8) - s_strict)
}

/// The probability of a log-odds.
pub fn prob(logodds: f64) -> f64 {
    1.0 / (1.0 + (-logodds).exp())
}

/// The contacts an alignment keeps: pairs of its aligned pairs (i, j), (k, l) whose residues i, k of structure 1 are
/// in contact and whose residues j, l of structure 2 are in contact too. `pairs`: the aligned pairs, residue indices
/// of structures 1 and 2 (each residue at most once), `ca1`, `ca2`: their C-alpha atoms.
pub fn contacts_kept(pairs: &[(usize, usize)], ca1: &[V3], ca2: &[V3]) -> usize {
    contact_counts(pairs, ca1, ca2).0
}

/// The contacts an alignment keeps and the pairs of its aligned pairs that could be one: those six or more residues
/// apart along the chain in both structures (a contact needs that). An alignment of six residues or fewer has none.
pub fn contact_counts(pairs: &[(usize, usize)], ca1: &[V3], ca2: &[V3]) -> (usize, usize) {
    let (mut kept, mut possible) = (0, 0);
    for (x, &(i, j)) in pairs.iter().enumerate() {
        for &(k, l) in &pairs[x + 1..] {
            if i.abs_diff(k) >= CONTACT_SEP && j.abs_diff(l) >= CONTACT_SEP {
                possible += 1;
                if dist2(&ca1[i], &ca1[k]) < CONTACT_CUT2 && dist2(&ca2[j], &ca2[l]) < CONTACT_CUT2
                {
                    kept += 1;
                }
            }
        }
    }
    (kept, possible)
}

/// `contact_counts` from the per-structure inputs of the two structures (`fold_inputs::StructInputs`, whose contacts
/// are those of this gate): the same numbers. The pairs of aligned pairs that could be a contact are all of them but
/// those closer than six residues in either structure, counted from the residues within five of each.
pub fn contact_counts_with(
    pairs: &[(usize, usize)],
    ca2: &[V3],
    s1: &crate::fold_inputs::StructInputs,
    s2: &crate::fold_inputs::StructInputs,
) -> (usize, usize) {
    const _: () = assert!(CONTACT_SEP == 6 && CONTACT_CUT2 == 64.0);
    let (n1, n2) = (s1.contacts.len(), s2.contacts.len());
    let (mut at1, mut at2) = (vec![usize::MAX; n1], vec![usize::MAX; n2]);
    for (x, &(i, j)) in pairs.iter().enumerate() {
        at1[i] = x;
        at2[j] = x;
    }
    let mut kept = 0;
    let (mut near1, mut near2, mut near_both) = (0usize, 0usize, 0usize);
    for &(i, j) in pairs {
        for &k in s1.contacts[i].iter().filter(|&&k| k as usize > i) {
            let y = at1[k as usize];
            if y == usize::MAX {
                continue;
            }
            let l = pairs[y].1;
            if j.abs_diff(l) >= CONTACT_SEP && dist2(&ca2[j], &ca2[l]) < CONTACT_CUT2 {
                kept += 1;
            }
        }
        for k in i + 1..(i + CONTACT_SEP).min(n1) {
            let y = at1[k];
            if y != usize::MAX {
                near1 += 1;
                near_both += usize::from(j.abs_diff(pairs[y].1) < CONTACT_SEP);
            }
        }
        near2 += (j + 1..(j + CONTACT_SEP).min(n2))
            .filter(|&l| at2[l] != usize::MAX)
            .count();
    }
    let n = pairs.len();
    let all = n * n.saturating_sub(1) / 2;
    (kept, all + near_both - near1 - near2)
}

/// The share of the log-odds the sequence model decides: g = min(1, max(0, 1 - m1 / GATE_END)), m1 the contacts
/// kept per aligned pair (`kept` of `n` aligned pairs), and 0 where no pair of aligned pairs could be a contact
/// (`possible` = 0, `contact_counts`): then the superposition is read as usual, no contact being no evidence.
pub fn gate(kept: usize, n: usize, possible: usize) -> f64 {
    if possible == 0 {
        return 0.0;
    }
    let m1 = kept as f64 / n.max(1) as f64;
    (1.0 - m1 / GATE_END).clamp(0.0, 1.0)
}

/// S = -ln P(X >= k), X binomial(n, SEQ_P0), with SEQ_P0 the identity of well-superposed pairs between proteins of
/// different folds (`SEQ_P0`): how unlikely `k` identical residues among `n` aligned pairs would be by chance.
/// Summed in log space over the binomial terms, so that it never underflows (S reaches thousands for long identical
/// alignments). 0 when k or n is 0.
pub fn chance_identity(k: usize, n: usize) -> f64 {
    if n == 0 || k == 0 {
        return 0.0;
    }
    let k = k.min(n);
    let p0 = SEQ_P0;
    let (lp, lq) = (p0.ln(), (-p0).ln_1p());
    // ln C(n, k), then the terms j = k..=n by their ratio, summed by a running log-sum-exp
    let mut t = k as f64 * lp + (n - k) as f64 * lq;
    for i in 1..=k {
        t += ((n - k + i) as f64).ln() - (i as f64).ln();
    }
    let (mut m, mut acc) = (t, 1.0);
    for j in k..n {
        t += ((n - j) as f64).ln() - ((j + 1) as f64).ln() + lp - lq;
        if t > m {
            acc = acc * (m - t).exp() + 1.0;
            m = t;
        } else {
            acc += (t - m).exp();
        }
    }
    (-(m + acc.ln())).max(0.0)
}

/// The sequence model's log-odds (`homology_seq_coef`) of its inputs: S (`chance_identity`), ln of the aligned pairs
/// (at least 1), ln of the shorter and of the longer length.
pub fn seq_logodds_of(x: &[f64; 4]) -> f64 {
    // ln n and ln shorter not read below the range the model was fitted on (S is one linear column, ln longer is left)
    let mut y = *x;
    for i in 1..3 {
        y[i] = at_least_first_knot(y[i], sc::KNOTS[i]);
    }
    seq_logodds_raw(&y)
}

/// The fitted sequence model on `x` as it stands (the vectors of `homology_seq_coef::TEST_VECTORS` are checked against it).
pub fn seq_logodds_raw(x: &[f64; 4]) -> f64 {
    let mut b = [0.0; sc::MU.len()];
    let mut at = 0;
    for (f, k) in x.iter().zip(sc::KNOTS.iter()) {
        at += spline(*f, k, &mut b[at..]);
    }
    debug_assert_eq!(at, sc::MU.len());
    let mut eta = sc::BETA[0];
    for i in 0..at {
        eta += (b[i] - sc::MU[i]) / sc::SD[i] * sc::BETA[i + 1];
    }
    eta
}

/// The sequence model's log-odds of an alignment with `k` identical residues among `n` aligned pairs, between
/// structures of `len1` and `len2` residues.
pub fn seq_logodds(k: usize, n: usize, len1: usize, len2: usize) -> f64 {
    let (a, b) = (len1 as f64, len2 as f64);
    seq_logodds_of(&[
        chance_identity(k, n),
        (n.max(1) as f64).ln(),
        a.min(b).ln(),
        a.max(b).ln(),
    ])
}

/// The log-odds: the feature model's (`full`) where the gate is shut (g = 0),
/// else (1 - g) of it plus g of the sequence model's (`seq`).
pub fn gated(full: f64, g: f64, seq: f64) -> f64 {
    if g > 0.0 {
        (1.0 - g) * full + g * seq
    } else {
        full
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gives_back_the_fit() {
        for (x, lo) in c::TEST_VECTORS.iter() {
            let got = logodds_raw(x);
            assert!(
                (got - lo).abs() <= 1e-9 * lo.abs().max(1.0),
                "{got} != {lo} for {x:?}"
            );
        }
    }

    #[test]
    fn model_shapes_agree() {
        assert_eq!(c::FEATURES.len(), N_FEATURES);
        assert_eq!(c::KNOTS.len(), N_FEATURES);
        let cols: usize = c::KNOTS
            .iter()
            .map(|k| if k.len() < 3 { 1 } else { k.len() - 1 })
            .sum();
        assert_eq!(cols, c::MU.len());
        assert_eq!(c::SD.len(), c::MU.len());
        let cols_base: usize = c::KNOTS[..26]
            .iter()
            .map(|k| if k.len() < 3 { 1 } else { k.len() - 1 })
            .sum();
        assert_eq!(cols_base, c::N_COLS_BASE);
        assert_eq!(c::BETA_STRICT.len(), c::N_COLS_BASE);
        assert_eq!(c::BETA_ANALOG.len(), c::MU.len() + 1);
        assert_eq!(c::BETA_HOMOLOG.len(), c::MU.len() + 1);
    }

    #[test]
    fn spline_is_linear_outside_its_knots_and_a_line_with_few_knots() {
        let k = [0.0, 1.0, 2.0, 3.0];
        let at = |x: f64| {
            let mut out = [0.0; 3];
            spline(x, &k, &mut out);
            out
        };
        // beyond the last knot and below the first, every column is linear in x
        for (lo, mid, hi) in [(4.0, 5.0, 6.0), (-3.0, -2.0, -1.0)] {
            let (a, b, c_) = (at(lo), at(mid), at(hi));
            for i in 0..3 {
                assert!((b[i] - (a[i] + c_[i]) / 2.0).abs() < 1e-9, "column {i}");
            }
        }
        // fewer than three knots: the feature alone
        let mut out = [9.0; 2];
        assert_eq!(spline(0.7, &[0.0, 1.0], &mut out), 1);
        assert_eq!(out[0], 0.7);
    }

    #[test]
    fn probability_of_log_odds() {
        assert!((prob(0.0) - 0.5).abs() < 1e-15);
        assert!(prob(40.0) > 0.999_999);
        assert!(prob(-40.0) < 1e-15);
    }

    #[test]
    fn the_sequence_model_gives_back_its_fit() {
        for (x, lo) in sc::TEST_VECTORS.iter() {
            let got = seq_logodds_raw(x);
            assert!(
                (got - lo).abs() <= 1e-9 * lo.abs().max(1.0),
                "{got} != {lo} for {x:?}"
            );
        }
        assert_eq!(sc::KNOTS.len(), 4);
        assert!(sc::KNOTS[0].is_empty(), "S is one linear column");
        assert_eq!(sc::BETA.len(), sc::MU.len() + 1);
    }

    #[test]
    fn chance_identity_matches_the_log_space_sum() {
        for &(k, n, s) in sc::CHANCE_VECTORS.iter() {
            let got = chance_identity(k, n);
            assert!(
                (got - s).abs() <= 1e-9 * s.abs().max(1.0),
                "S({k}, {n}) = {got}, not {s}"
            );
        }
        // more identical residues are never less evidence, at a fixed alignment size
        for n in [1, 8, 33, 300] {
            let mut last = -1.0;
            for k in 0..=n {
                let s = chance_identity(k, n);
                assert!(s >= last, "S({k}, {n}) = {s} < {last}");
                last = s;
            }
        }
    }

    #[test]
    fn the_sequence_model_rises_with_identity_at_a_fixed_size() {
        // S's coefficient is positive (read at run time: the generated constant may change with a new fit)
        assert!(std::hint::black_box(sc::BETA[1]) > 0.0);
        for (n, a, b) in [(8, 40, 300), (33, 35, 228), (120, 130, 500)] {
            let mut last = f64::NEG_INFINITY;
            for k in 0..=n {
                let lo = seq_logodds(k, n, a, b);
                assert!(lo >= last, "k {k} of {n}: {lo} < {last}");
                last = lo;
            }
        }
    }

    /// An ideal alpha helix: 1.5 A rise, 100 degrees per residue, radius 2.3 A.
    fn helix(n: usize) -> Vec<V3> {
        (0..n)
            .map(|i| {
                let a = (i as f64) * 100f64.to_radians();
                [2.3 * a.cos(), 2.3 * a.sin(), 1.5 * i as f64]
            })
            .collect()
    }

    /// A beta hairpin: two straight strands 3.3 A apart along x, residues 3.4 A apart along z.
    fn hairpin(n: usize) -> Vec<V3> {
        let half = n / 2;
        (0..n)
            .map(|i| {
                if i < half {
                    [0.0, 0.0, 3.4 * i as f64]
                } else {
                    [4.8, 0.0, 3.4 * (n - 1 - i) as f64]
                }
            })
            .collect()
    }

    #[test]
    fn a_helix_keeps_no_contact_and_a_hairpin_keeps_its_own() {
        let h = helix(40);
        let pairs: Vec<(usize, usize)> = (0..40).map(|i| (i, i)).collect();
        assert_eq!(contacts_kept(&pairs, &h, &h), 0);
        let (_, possible) = contact_counts(&pairs, &h, &h);
        assert_eq!(gate(0, pairs.len(), possible), 1.0);
        let p = hairpin(30);
        let pairs: Vec<(usize, usize)> = (0..30).map(|i| (i, i)).collect();
        let kept = contacts_kept(&pairs, &p, &p);
        assert!(kept > 0);
        let (_, possible) = contact_counts(&pairs, &p, &p);
        assert!(gate(kept, pairs.len(), possible) < 1.0);
        // the hairpin against the helix: the helix keeps none of the hairpin's contacts
        let pairs: Vec<(usize, usize)> = (0..30).map(|i| (i, i)).collect();
        assert_eq!(contacts_kept(&pairs, &p, &h), 0);
    }

    #[test]
    fn contacts_at_the_limits_of_distance_and_separation() {
        // residues 100 A apart along x, but residue `j` moved to `d` A of residue `i`
        let chain = |i: usize, j: usize, d: f64| -> Vec<V3> {
            (0..12)
                .map(|k| {
                    if k == j {
                        [100.0 * i as f64 + d, 0.0, 0.0]
                    } else {
                        [100.0 * k as f64, 0.0, 0.0]
                    }
                })
                .collect()
        };
        let pairs: Vec<(usize, usize)> = (0..12).map(|k| (k, k)).collect();
        let kept = |c: &[V3]| contacts_kept(&pairs, c, c);
        assert_eq!(kept(&chain(2, 8, 7.99)), 1, "6 apart, 7.99 A");
        assert_eq!(kept(&chain(2, 8, 8.01)), 0, "6 apart, 8.01 A");
        assert_eq!(kept(&chain(2, 7, 7.99)), 0, "5 apart");
        // in contact in one structure only: not kept
        assert_eq!(
            contacts_kept(&pairs, &chain(2, 8, 7.0), &chain(2, 8, 9.0)),
            0
        );
        // six apart in structure 1 but two apart in structure 2 (aligned pairs (2, 2) and (8, 4)): not kept
        let shifted = [(2, 2), (8, 4)];
        assert_eq!(
            contacts_kept(&shifted, &chain(2, 8, 7.0), &chain(2, 4, 7.0)),
            0
        );
        assert_eq!(
            contacts_kept(&[(2, 2), (8, 8)], &chain(2, 8, 7.0), &chain(2, 8, 7.0)),
            1
        );
        // a hairpin of 30 residues aligned to itself keeps its own contacts, exactly
        let h = hairpin(30);
        let pairs: Vec<(usize, usize)> = (0..30).map(|k| (k, k)).collect();
        assert_eq!(contacts_kept(&pairs, &h, &h), 36);
    }

    #[test]
    fn the_gate_and_the_mix() {
        assert_eq!(gate(0, 100, 4950), 1.0);
        assert!((gate(2, 100, 4950) - 0.6).abs() < 1e-12);
        assert_eq!(gate(5, 100, 4950), 0.0);
        assert_eq!(gate(50, 100, 4950), 0.0);
        // shut: the full model's log-odds bit for bit, whatever the sequence model says
        let full = 1.234_567_890_123;
        assert_eq!(gated(full, 0.0, f64::NAN).to_bits(), full.to_bits());
        assert_eq!(gated(full, 1.0, -3.0), -3.0);
        assert!((gated(2.0, 0.25, -2.0) - 1.0).abs() < 1e-15);
    }

    /// An alignment too small to hold two aligned residues six apart can keep no contact, whatever it looks like.
    #[test]
    fn a_small_alignment_never_opens_the_gate() {
        // five aligned residues: no pair is six or more apart along the chain
        let pep = helix(5);
        let big = helix(40);
        let pairs: Vec<(usize, usize)> = (0..5).map(|i| (i, i)).collect();
        assert_eq!(contact_counts(&pairs, &big, &pep), (0, 0));
        assert_eq!(gate(0, 5, 0), 0.0);
        // seven residues have exactly one pair (the ends) that could be a contact
        let pairs: Vec<(usize, usize)> = (0..7).map(|i| (i, i)).collect();
        assert_eq!(contact_counts(&pairs, &big, &big).1, 1);
        // a longer alignment that keeps none is as before
        assert_eq!(gate(0, 40, 561), 1.0);
    }

    /// The sequence model is not read below the range it was fitted on: a 5-residue structure aligned to a protein of
    /// 300 residues, five aligned pairs, gets the model's value at its smallest fitted size (extended, it gave 0.18).
    #[test]
    fn the_sequence_model_is_not_extended_below_its_fit() {
        let tiny = seq_logodds(0, 5, 5, 300);
        assert!(prob(tiny) < 0.05, "prob {}", prob(tiny));
        // the raised inputs are the edge of the fit: the same value as a pair at that edge
        let edge = seq_logodds_raw(&[0.0, sc::KNOTS[1][0], sc::KNOTS[2][0], 300f64.ln()]);
        assert!((tiny - edge).abs() < 1e-12, "{tiny} vs {edge}");
        // inside the fit, and above it, nothing changes; the longer length is never raised
        for x in [
            [chance_identity(2, 60), 60f64.ln(), 80f64.ln(), 250f64.ln()],
            [0.0, 400f64.ln(), 900f64.ln(), 2000f64.ln()],
            [0.0, 40f64.ln(), 39f64.ln(), 39f64.ln()],
        ] {
            assert_eq!(
                seq_logodds_of(&x).to_bits(),
                seq_logodds_raw(&x).to_bits(),
                "{x:?}"
            );
        }
    }

    /// The shorter length is not read below the fitted range in the feature model; the evidence features are not.
    #[test]
    fn the_feature_model_raises_only_its_shorter_length() {
        let mut x = c::TEST_VECTORS[0].0;
        x[10] = 5f64.ln(); // short_ln: a 5-residue structure
        x[0] = -400.0; // ln_p_model_0: far more evidence than the fit saw
        let y = within_fit(&x);
        assert_eq!(y[10], c::KNOTS[10][0]);
        assert_eq!(y[0], -400.0);
        assert_eq!(y[11], x[11], "the longer length is not changed");
        assert_eq!(logodds(&x).to_bits(), logodds_raw(&y).to_bits());
        // a length above the first knot is left as it is
        let mut z = c::TEST_VECTORS[0].0;
        z[10] = c::KNOTS[10][0] + 1.0;
        assert_eq!(within_fit(&z)[10], z[10]);
    }
}
