//! Structural contact, spatial-neighbourhood, and core-containment features read by the homology
//! probability model (`crate::homology`), and exposed via the optional `fold_inputs` column.
//!
//! Every number comes from the aligned pairs of the reported alignment (`Summary::aligned_pairs`, the pairs the
//! contact gate reads) and the C-alpha atoms, except the last two, which come from the flexible solution's bodies
//! using the baseline chance identity `homology::SEQ_P0`.

use crate::geom::{dist2, V3};

/// The contact cut of the contact gate (C-alpha within 8 A) ...
const CUT2: f64 = crate::homology::CONTACT_CUT2;
/// ... and the sequence-separation bands of the contacts: [6, 12), [12, 24), [24, inf).
const BANDS: [usize; 3] = [6, 12, 24];
/// lDDT: inclusion radius 15 A and the four tolerances.
const LDDT_R2: f64 = 225.0;
const LDDT_TOL: [f64; 4] = [0.5, 1.0, 2.0, 4.0];
/// Neighbourhood of a residue for the aligned-neighbour share: C-alpha within 12 A.
const NB_R2: f64 = 144.0;
/// Well-superposed pairs: within 5 A after their body's superposition.
const CORE_R2: f64 = 25.0;

/// Names of the values of `fold_inputs`, in order.
pub const NAMES: [&str; 32] = [
    "lddt_1",
    "lddt_2",
    "kept1_b0",
    "kept1_b1",
    "kept1_b2",
    "kept2_b0",
    "kept2_b1",
    "kept2_b2",
    "aln_contacts1_b0",
    "aln_contacts1_b1",
    "aln_contacts1_b2",
    "aln_contacts2_b0",
    "aln_contacts2_b1",
    "aln_contacts2_b2",
    "all_contacts1_b0",
    "all_contacts1_b1",
    "all_contacts1_b2",
    "all_contacts2_b0",
    "all_contacts2_b1",
    "all_contacts2_b2",
    "nb_share_mean_1",
    "nb_share_low_1",
    "nb_share_mean_2",
    "nb_share_low_2",
    "pattern_gap_max_b0",
    "pattern_gap_max_b1",
    "pattern_gap_max_b2",
    "pattern_gap_mean_b0",
    "pattern_gap_mean_b1",
    "pattern_gap_mean_b2",
    "core5_pairs",
    "core5_ident",
];

/// The band of a sequence separation, None below 6.
fn band(sep: usize) -> Option<usize> {
    if sep < BANDS[0] {
        None
    } else if sep < BANDS[1] {
        Some(0)
    } else if sep < BANDS[2] {
        Some(1)
    } else {
        Some(2)
    }
}

/// Contacts of each residue of a structure, per band (all residues).
fn contacts_per_residue(ca: &[V3]) -> Vec<[u32; 3]> {
    let mut out = vec![[0u32; 3]; ca.len()];
    for i in 0..ca.len() {
        for k in i + BANDS[0]..ca.len() {
            if dist2(&ca[i], &ca[k]) < CUT2 {
                let b = band(k - i).expect("separation of at least 6");
                out[i][b] += 1;
                out[k][b] += 1;
            }
        }
    }
    out
}

/// What the probability of homology reads of one structure whatever the pair (computed per pair: kept in every
/// structure of a database, the lists would grow the memory of a large search by a third or more): its contacts per
/// band in total (`contacts_per_residue` summed and halved), and for every residue its contacts (C-alpha within 8 A,
/// six or more residues apart, in increasing order) and its neighbours (C-alpha within 12 A, itself excluded, in
/// increasing order).
#[derive(Debug, Clone, Default)]
pub struct StructInputs {
    pub all_contacts: [u64; 3],
    pub contacts: Vec<Vec<u32>>,
    pub neighbours: Vec<Vec<u32>>,
}

impl StructInputs {
    pub fn of(ca: &[V3]) -> Self {
        let n = ca.len();
        let mut contacts = vec![Vec::new(); n];
        let mut neighbours = vec![Vec::new(); n];
        let mut all = [0u64; 3];
        for i in 0..n {
            for k in i + 1..n {
                let d2 = dist2(&ca[i], &ca[k]);
                if d2 < NB_R2 {
                    neighbours[i].push(k as u32);
                    neighbours[k].push(i as u32);
                }
                if k >= i + BANDS[0] && d2 < CUT2 {
                    contacts[i].push(k as u32);
                    contacts[k].push(i as u32);
                    all[band(k - i).expect("separation of at least 6")] += 1;
                }
            }
        }
        for v in contacts.iter_mut().chain(neighbours.iter_mut()) {
            v.sort_unstable();
        }
        Self {
            all_contacts: all,
            contacts,
            neighbours,
        }
    }
}

/// The values 2..24 of `from_pairs`, the ones the probability of homology reads (kept contacts, contacts among the
/// aligned residues, all contacts, aligned-neighbour shares), from the per-structure inputs `s1`, `s2` of `ca1`,
/// `ca2`: the same numbers, without the pairs of aligned pairs that are not in contact.
pub fn prob_values(
    pairs: &[(usize, usize)],
    ca2: &[V3],
    s1: &StructInputs,
    s2: &StructInputs,
) -> [f64; 22] {
    let (n1, n2) = (s1.contacts.len(), s2.contacts.len());
    // the aligned pair of each residue
    let (mut at1, mut at2) = (vec![u32::MAX; n1], vec![u32::MAX; n2]);
    for (x, &(i, j)) in pairs.iter().enumerate() {
        at1[i] = x as u32;
        at2[j] = x as u32;
    }
    let (mut kept1, mut kept2, mut c1, mut c2) = ([0u64; 3], [0u64; 3], [0u64; 3], [0u64; 3]);
    for &(i, j) in pairs {
        // each unordered pair of aligned pairs once: from its residue of lower index
        for &k in s1.contacts[i].iter().filter(|&&k| k as usize > i) {
            let y = at1[k as usize];
            if y == u32::MAX {
                continue;
            }
            let b1 = band(k as usize - i).expect("contact");
            c1[b1] += 1;
            let l = pairs[y as usize].1;
            if let Some(b2) = band(j.abs_diff(l)) {
                if dist2(&ca2[j], &ca2[l]) < CUT2 {
                    kept1[b1] += 1;
                    kept2[b2] += 1;
                }
            }
        }
        for &l in s2.contacts[j].iter().filter(|&&l| l as usize > j) {
            if at2[l as usize] != u32::MAX {
                c2[band(l as usize - j).expect("contact")] += 1;
            }
        }
    }
    let share = |aligned: &mut dyn Iterator<Item = usize>, at: &[u32], s: &StructInputs| {
        let (mut sum, mut low, mut n) = (0.0, 0usize, 0usize);
        for i in aligned {
            let nb = &s.neighbours[i];
            let a = nb.iter().filter(|&&k| at[k as usize] != u32::MAX).count();
            if !nb.is_empty() {
                let v = a as f64 / nb.len() as f64;
                sum += v;
                low += usize::from(v < 0.5);
                n += 1;
            }
        }
        if n == 0 {
            (0.0, 0.0)
        } else {
            (sum / n as f64, low as f64 / n as f64)
        }
    };
    let (m1, l1) = share(&mut pairs.iter().map(|p| p.0), &at1, s1);
    let (m2, l2) = share(&mut pairs.iter().map(|p| p.1), &at2, s2);
    let mut v = [0.0; 22];
    for (k, a) in [&kept1, &kept2, &c1, &c2, &s1.all_contacts, &s2.all_contacts]
        .iter()
        .enumerate()
    {
        for b in 0..3 {
            v[3 * k + b] = a[b] as f64;
        }
    }
    v[18] = m1;
    v[19] = l1;
    v[20] = m2;
    v[21] = l2;
    v
}

/// lDDT of the aligned pairs with structure `r` (0 or 1) as reference: for each aligned pair, the other aligned pairs
/// within 15 A of it in the reference, and the share of the four tolerances their distance in the other structure
/// keeps; the mean over the aligned pairs that have such a neighbour (0 when none has).
fn lddt(pairs: &[(usize, usize)], ca1: &[V3], ca2: &[V3], r: usize) -> f64 {
    let (mut sum, mut n) = (0.0, 0usize);
    for (x, &(i, j)) in pairs.iter().enumerate() {
        let (mut kept, mut tot) = (0usize, 0usize);
        for (y, &(k, l)) in pairs.iter().enumerate() {
            if x == y {
                continue;
            }
            let (d1, d2) = (dist2(&ca1[i], &ca1[k]), dist2(&ca2[j], &ca2[l]));
            if (if r == 0 { d1 } else { d2 }) >= LDDT_R2 {
                continue;
            }
            let diff = (d1.sqrt() - d2.sqrt()).abs();
            tot += LDDT_TOL.len();
            kept += LDDT_TOL.iter().filter(|t| diff < **t).count();
        }
        if tot > 0 {
            sum += kept as f64 / tot as f64;
            n += 1;
        }
    }
    if n == 0 {
        0.0
    } else {
        sum / n as f64
    }
}

/// For the aligned residues of a structure: the mean share of their neighbours (C-alpha within 12 A, the residue
/// itself excluded) that are aligned too, and the share of aligned residues with fewer than half (residues with no
/// neighbour left out; 0, 0 when none is left).
fn nb_share(aligned: &[usize], ca: &[V3]) -> (f64, f64) {
    let mut is_aln = vec![false; ca.len()];
    for &i in aligned {
        is_aln[i] = true;
    }
    let (mut sum, mut low, mut n) = (0.0, 0usize, 0usize);
    for &i in aligned {
        let (mut deg, mut a) = (0usize, 0usize);
        for (k, p) in ca.iter().enumerate() {
            if k != i && dist2(&ca[i], p) < NB_R2 {
                deg += 1;
                a += usize::from(is_aln[k]);
            }
        }
        if deg > 0 {
            let s = a as f64 / deg as f64;
            sum += s;
            low += usize::from(s < 0.5);
            n += 1;
        }
    }
    if n == 0 {
        (0.0, 0.0)
    } else {
        (sum / n as f64, low as f64 / n as f64)
    }
}

/// The 30 values of `NAMES` read from the aligned pairs (all but the last two).
pub fn from_pairs(pairs: &[(usize, usize)], ca1: &[V3], ca2: &[V3]) -> Vec<f64> {
    let mut v = Vec::with_capacity(NAMES.len());
    v.push(lddt(pairs, ca1, ca2, 0));
    v.push(lddt(pairs, ca1, ca2, 1));
    // contacts among the aligned residues: kept in both (band of structure 1, structure 2 at least 6 apart too), and
    // present in each structure
    // (check c1: a kept contact can fall in another band in each structure; kept1 is banded by structure 1's
    // separation, kept2 by structure 2's, so that kept1 <= aln_contacts1 and kept2 <= aln_contacts2 band by band)
    let (mut kept1, mut kept2, mut c1, mut c2) = ([0u64; 3], [0u64; 3], [0u64; 3], [0u64; 3]);
    for (x, &(i, j)) in pairs.iter().enumerate() {
        for &(k, l) in &pairs[x + 1..] {
            let (b1, b2) = (band(i.abs_diff(k)), band(j.abs_diff(l)));
            let in1 = b1.is_some() && dist2(&ca1[i], &ca1[k]) < CUT2;
            let in2 = b2.is_some() && dist2(&ca2[j], &ca2[l]) < CUT2;
            if in1 {
                c1[b1.expect("band")] += 1;
            }
            if in2 {
                c2[b2.expect("band")] += 1;
            }
            if in1 && in2 {
                kept1[b1.expect("band")] += 1;
                kept2[b2.expect("band")] += 1;
            }
        }
    }
    let (r1, r2) = (contacts_per_residue(ca1), contacts_per_residue(ca2));
    let (mut t1, mut t2) = ([0u64; 3], [0u64; 3]);
    for (t, r) in [(&mut t1, &r1), (&mut t2, &r2)] {
        for c in r {
            for b in 0..3 {
                t[b] += u64::from(c[b]);
            }
        }
        for x in t.iter_mut() {
            *x /= 2;
        }
    }
    for a in [&kept1, &kept2, &c1, &c2, &t1, &t2] {
        v.extend(a.iter().map(|x| *x as f64));
    }
    let (m1, l1) = nb_share(&pairs.iter().map(|p| p.0).collect::<Vec<_>>(), ca1);
    let (m2, l2) = nb_share(&pairs.iter().map(|p| p.1).collect::<Vec<_>>(), ca2);
    v.extend([m1, l1, m2, l2]);
    // the contact pattern of two aligned residues: their contacts per band in their whole structures
    let (mut gmax, mut gsum) = ([0.0f64; 3], [0.0f64; 3]);
    for &(i, j) in pairs {
        for b in 0..3 {
            let g = (f64::from(r1[i][b]) - f64::from(r2[j][b])).abs();
            gmax[b] = gmax[b].max(g);
            gsum[b] += g;
        }
    }
    let n = pairs.len().max(1) as f64;
    v.extend(gmax);
    v.extend(gsum.iter().map(|s| s / n));
    v
}

/// The last two values of `NAMES`: the aligned pairs of the flexible solution within 5 A after their body's
/// superposition, and how many of them are identical residues. `pairs`, `pair_seg`, `tr`: the flexible solution;
/// `mv`, `fx`: the moved and the fixed structure's C-alpha atoms and sequences.
pub fn core5<T: Fn(usize, &V3) -> V3>(
    pairs: &[(u32, u32)],
    pair_seg: &[u16],
    tr: T,
    mv: (&[V3], &[u8]),
    fx: (&[V3], &[u8]),
) -> (usize, usize) {
    let (mut n, mut id) = (0, 0);
    for (k, &(i, j)) in pairs.iter().enumerate() {
        let (i, j) = (i as usize, j as usize);
        if dist2(&tr(pair_seg[k] as usize, &mv.0[i]), &fx.0[j]) <= CORE_R2 {
            n += 1;
            id += usize::from(mv.1[i] == fx.1[j]);
        }
    }
    (n, id)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(n: usize, step: f64) -> Vec<V3> {
        (0..n).map(|i| [i as f64 * step, 0.0, 0.0]).collect()
    }

    fn helix(n: usize) -> Vec<V3> {
        (0..n)
            .map(|i| {
                let t = i as f64 * 100f64.to_radians();
                [2.3 * t.cos(), 2.3 * t.sin(), 1.5 * i as f64]
            })
            .collect()
    }

    #[test]
    fn identical_structures_have_lddt_one_and_keep_every_contact() {
        let ca = helix(40);
        let pairs: Vec<_> = (0..40).map(|i| (i, i)).collect();
        let v = from_pairs(&pairs, &ca, &ca);
        assert_eq!(v.len(), NAMES.len() - 2);
        assert!((v[0] - 1.0).abs() < 1e-12 && (v[1] - 1.0).abs() < 1e-12);
        // kept (both bandings) = contacts among aligned = all contacts, per band
        for b in 0..3 {
            assert_eq!(v[2 + b], v[5 + b]);
            assert_eq!(v[5 + b], v[8 + b]);
            assert_eq!(v[8 + b], v[11 + b]);
            assert_eq!(v[11 + b], v[14 + b]);
        }
        // every neighbour aligned; no pattern gap
        assert_eq!((v[20], v[21], v[22], v[23]), (1.0, 0.0, 1.0, 0.0));
        assert!(v[24..30].iter().all(|x| *x == 0.0));
    }

    #[test]
    fn a_stretched_line_has_no_contact_and_a_low_lddt() {
        let (a, b) = (line(20, 3.8), line(20, 7.6));
        let pairs: Vec<_> = (0..20).map(|i| (i, i)).collect();
        let v = from_pairs(&pairs, &a, &b);
        assert!(v[2..20].iter().all(|x| *x == 0.0));
        assert!(v[0] < 0.5);
    }

    #[test]
    fn prob_values_are_those_of_from_pairs() {
        // random chains (a walk of 3.8 A steps folded back on itself) and random monotone alignments with gaps
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        let chain = |n: usize, next: &mut dyn FnMut() -> f64| -> Vec<V3> {
            let mut p = vec![[0.0; 3]];
            for _ in 1..n {
                let last = p[p.len() - 1];
                let (th, ph) = (
                    next() * std::f64::consts::PI,
                    next() * 2.0 * std::f64::consts::PI,
                );
                let step = [
                    3.8 * th.sin() * ph.cos(),
                    3.8 * th.sin() * ph.sin(),
                    3.8 * th.cos(),
                ];
                // a pull towards the origin keeps the chain compact
                p.push([
                    0.9 * last[0] + step[0],
                    0.9 * last[1] + step[1],
                    0.9 * last[2] + step[2],
                ]);
            }
            p
        };
        let mut with_kept = 0;
        for trial in 0..60 {
            let (n1, n2) = (20 + trial * 3, 15 + (trial * 7) % 140);
            let (a, b) = (chain(n1, &mut next), chain(n2, &mut next));
            let mut pairs = Vec::new();
            let (mut i, mut j) = (0usize, 0usize);
            while i < n1 && j < n2 {
                let r = next();
                if r < 0.7 {
                    pairs.push((i, j));
                    i += 1;
                    j += 1;
                } else if r < 0.85 {
                    i += 1;
                } else {
                    j += 1;
                }
            }
            let want = from_pairs(&pairs, &a, &b);
            let (sa, sb) = (StructInputs::of(&a), StructInputs::of(&b));
            let got = prob_values(&pairs, &b, &sa, &sb);
            assert_eq!(&want[2..24], &got[..], "trial {trial}");
            with_kept += usize::from(got[0] + got[1] + got[2] > 0.0);
            assert_eq!(
                crate::homology::contact_counts(&pairs, &a, &b),
                crate::homology::contact_counts_with(&pairs, &b, &sa, &sb),
                "trial {trial}"
            );
            // pairs out of order (the chimera of a flexible alignment): the same counts
            let mut shuffled = pairs.clone();
            shuffled.reverse();
            shuffled.rotate_left(pairs.len() / 3);
            assert_eq!(
                crate::homology::contact_counts(&shuffled, &a, &b),
                crate::homology::contact_counts_with(&shuffled, &b, &sa, &sb),
                "trial {trial}"
            );
            assert_eq!(
                &from_pairs(&shuffled, &a, &b)[2..24],
                &prob_values(&shuffled, &b, &sa, &sb)[..],
                "trial {trial}"
            );
        }
        // the chains are compact enough for alignments to keep contacts
        assert!(with_kept > 30, "{with_kept}");
    }

    #[test]
    fn bands_split_at_6_12_24() {
        assert_eq!(band(5), None);
        assert_eq!(band(6), Some(0));
        assert_eq!(band(11), Some(0));
        assert_eq!(band(12), Some(1));
        assert_eq!(band(23), Some(1));
        assert_eq!(band(24), Some(2));
    }

    #[test]
    fn core5_counts_pairs_within_5_a_and_their_identities() {
        let a = line(4, 3.8);
        let b: Vec<V3> = a.iter().map(|p| [p[0] + 4.0, p[1], p[2]]).collect();
        let pairs = [(0u32, 0u32), (1, 1), (2, 2), (3, 3)];
        let seg = [0u16; 4];
        let shift = |_: usize, p: &V3| [p[0] + 4.0, p[1], p[2]];
        let (n, id) = core5(&pairs, &seg, shift, (&a, b"ACDE"), (&b, b"ACDF"));
        assert_eq!((n, id), (4, 3));
        let none = |_: usize, p: &V3| *p;
        let (n, _) = core5(&pairs, &seg, none, (&a, b"ACDE"), (&b, b"ACDF"));
        assert_eq!(n, 4); // 4 A apart: within 5 A
        let far = |_: usize, p: &V3| [p[0] - 2.0, p[1], p[2]];
        assert_eq!(core5(&pairs, &seg, far, (&a, b"AAAA"), (&b, b"AAAA")).0, 0);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Topology features: secondary-structure elements, their matching
// through the aligned pairs, and whether their order, connections, sheet pairings and contacts are kept.

/// Names of the values of `topo_inputs`, in order: per structure (1, 2) elements, matched, consecutive pairs,
/// connections kept, strand pairings, pairings kept, element contacts, contacts kept.
pub const TOPO_NAMES: [&str; 16] = [
    "sse_1",
    "sse_matched_1",
    "consec_1",
    "conn_kept_1",
    "pairings_1",
    "pairings_kept_1",
    "sse_contacts_1",
    "sse_contacts_kept_1",
    "sse_2",
    "sse_matched_2",
    "consec_2",
    "conn_kept_2",
    "pairings_2",
    "pairings_kept_2",
    "sse_contacts_2",
    "sse_contacts_kept_2",
];

/// Secondary-structure elements: (type, first, last) of runs of helix (H, G, I) of at least 5 residues and of
/// strand (E) of at least 3, in sequence order.
pub fn elements(ss: &[char]) -> Vec<(char, usize, usize)> {
    let kind = |c: char| match c {
        'H' | 'G' | 'I' => 'H',
        'E' => 'E',
        _ => ' ',
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < ss.len() {
        let k = kind(ss[i]);
        let mut j = i;
        while j + 1 < ss.len() && kind(ss[j + 1]) == k {
            j += 1;
        }
        let len = j - i + 1;
        if (k == 'H' && len >= 5) || (k == 'E' && len >= 3) {
            out.push((k, i, j));
        }
        i = j + 1;
    }
    out
}

/// Element of each residue (None outside elements).
fn element_of(n: usize, el: &[(char, usize, usize)]) -> Vec<Option<usize>> {
    let mut out = vec![None; n];
    for (k, &(_, a, b)) in el.iter().enumerate() {
        for x in out.iter_mut().take(b + 1).skip(a) {
            *x = Some(k);
        }
    }
    out
}

/// Pairs of elements with at least `need` residue pairs closer than sqrt(cut2), restricted to strands when
/// `strands_only`.
fn element_contacts(
    ca: &[V3],
    el: &[(char, usize, usize)],
    cut2: f64,
    need: usize,
    strands_only: bool,
) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for x in 0..el.len() {
        for y in x + 1..el.len() {
            if strands_only && (el[x].0 != 'E' || el[y].0 != 'E') {
                continue;
            }
            let mut c = 0;
            'outer: for i in el[x].1..=el[x].2 {
                for j in el[y].1..=el[y].2 {
                    if dist2(&ca[i], &ca[j]) < cut2 {
                        c += 1;
                        if c >= need {
                            break 'outer;
                        }
                    }
                }
            }
            if c >= need {
                out.push((x, y));
            }
        }
    }
    out
}

/// Mutual matching of elements: element x of structure 1 to the element of structure 2 holding most of its aligned
/// residues, of the same type, with at least max(2, ceil(len / 3)) of them; kept when that element's own choice is
/// x. Returns the partner of each element of 1 and of 2.
fn match_elements(
    pairs: &[(usize, usize)],
    e1: &[(char, usize, usize)],
    e2: &[(char, usize, usize)],
    of1: &[Option<usize>],
    of2: &[Option<usize>],
) -> (Vec<Option<usize>>, Vec<Option<usize>>) {
    let choose =
        |el: &[(char, usize, usize)], other: &[(char, usize, usize)], hits: &[Vec<usize>]| {
            el.iter()
                .enumerate()
                .map(|(x, &(k, a, b))| {
                    let len = b - a + 1;
                    let need = 2.max(len.div_ceil(3));
                    let mut count = std::collections::HashMap::new();
                    for &y in &hits[x] {
                        *count.entry(y).or_insert(0usize) += 1;
                    }
                    count
                        .into_iter()
                        .filter(|&(y, c)| other[y].0 == k && c >= need)
                        .max_by_key(|&(y, c)| (c, std::cmp::Reverse(y)))
                        .map(|(y, _)| y)
                })
                .collect::<Vec<_>>()
        };
    let mut h1 = vec![Vec::new(); e1.len()];
    let mut h2 = vec![Vec::new(); e2.len()];
    for &(i, j) in pairs {
        if let (Some(x), Some(y)) = (of1[i], of2[j]) {
            h1[x].push(y);
            h2[y].push(x);
        }
    }
    let (c1, c2) = (choose(e1, e2, &h1), choose(e2, e1, &h2));
    let m1: Vec<Option<usize>> = c1
        .iter()
        .enumerate()
        .map(|(x, y)| y.filter(|&y| c2[y] == Some(x)))
        .collect();
    let mut m2 = vec![None; e2.len()];
    for (x, y) in m1.iter().enumerate() {
        if let Some(y) = *y {
            m2[y] = Some(x);
        }
    }
    (m1, m2)
}

/// The 8 counts of one structure (see TOPO_NAMES), its partner map `m` into the other structure, whose pairings and
/// contacts are `pair_o` and `cont_o`.
fn topo_counts(
    m: &[Option<usize>],
    pair_s: &[(usize, usize)],
    cont_s: &[(usize, usize)],
    pair_o: &std::collections::HashSet<(usize, usize)>,
    cont_o: &std::collections::HashSet<(usize, usize)>,
) -> [f64; 8] {
    let n = m.len();
    let matched = m.iter().filter(|x| x.is_some()).count();
    let consec = n.saturating_sub(1);
    let conn = (0..consec)
        .filter(|&x| matches!((m[x], m[x + 1]), (Some(a), Some(b)) if b == a + 1))
        .count();
    let kept = |g: &[(usize, usize)], o: &std::collections::HashSet<(usize, usize)>| {
        g.iter()
            .filter(|&&(x, y)| match (m[x], m[y]) {
                (Some(a), Some(b)) => o.contains(&(a.min(b), a.max(b))),
                _ => false,
            })
            .count()
    };
    [
        n as f64,
        matched as f64,
        consec as f64,
        conn as f64,
        pair_s.len() as f64,
        kept(pair_s, pair_o) as f64,
        cont_s.len() as f64,
        kept(cont_s, cont_o) as f64,
    ]
}

/// The 16 values of TOPO_NAMES for the aligned pairs of two structures.
pub fn topo(
    pairs: &[(usize, usize)],
    ca1: &[V3],
    ss1: &[char],
    ca2: &[V3],
    ss2: &[char],
) -> Vec<f64> {
    let (e1, e2) = (elements(ss1), elements(ss2));
    let (of1, of2) = (element_of(ca1.len(), &e1), element_of(ca2.len(), &e2));
    let (m1, m2) = match_elements(pairs, &e1, &e2, &of1, &of2);
    let (p1, p2) = (
        element_contacts(ca1, &e1, 5.5 * 5.5, 2, true),
        element_contacts(ca2, &e2, 5.5 * 5.5, 2, true),
    );
    let (c1, c2) = (
        element_contacts(ca1, &e1, 64.0, 3, false),
        element_contacts(ca2, &e2, 64.0, 3, false),
    );
    let set = |g: &[(usize, usize)]| g.iter().copied().collect::<std::collections::HashSet<_>>();
    let mut v = topo_counts(&m1, &p1, &c1, &set(&p2), &set(&c2)).to_vec();
    v.extend(topo_counts(&m2, &p2, &c2, &set(&p1), &set(&c1)));
    v
}

#[cfg(test)]
mod topo_tests {
    use super::*;

    /// A beta-alpha-beta-alpha unit: two strands paired side by side, two helices.
    fn toy() -> (Vec<V3>, Vec<char>) {
        let mut ca = Vec::new();
        let mut ss = Vec::new();
        let strand = |x0: f64, y: f64, ca: &mut Vec<V3>, ss: &mut Vec<char>| {
            for i in 0..5 {
                ca.push([x0 + i as f64 * 3.3, y, 0.0]);
                ss.push('E');
            }
        };
        let helix = |z: f64, ca: &mut Vec<V3>, ss: &mut Vec<char>| {
            for i in 0..8 {
                let t = i as f64 * 100f64.to_radians();
                ca.push([
                    5.0 + 2.3 * t.cos(),
                    12.0 + 2.3 * t.sin(),
                    z + 1.5 * i as f64,
                ]);
                ss.push('H');
            }
        };
        strand(0.0, 0.0, &mut ca, &mut ss);
        helix(20.0, &mut ca, &mut ss);
        strand(0.0, 4.8, &mut ca, &mut ss);
        helix(40.0, &mut ca, &mut ss);
        (ca, ss)
    }

    #[test]
    fn elements_of_the_toy() {
        let (_, ss) = toy();
        let e = elements(&ss);
        assert_eq!(e.iter().map(|x| x.0).collect::<String>(), "EHEH");
    }

    #[test]
    fn identical_structures_keep_everything() {
        let (ca, ss) = toy();
        let pairs: Vec<_> = (0..ca.len()).map(|i| (i, i)).collect();
        let v = topo(&pairs, &ca, &ss, &ca, &ss);
        assert_eq!(v.len(), TOPO_NAMES.len());
        // 4 elements matched, 3 connections kept, 1 strand pairing kept
        assert_eq!(&v[0..6], &[4.0, 4.0, 3.0, 3.0, 1.0, 1.0]);
        assert_eq!(v[6], v[7]);
        assert_eq!(&v[0..8], &v[8..16]);
    }

    #[test]
    fn a_shifted_alignment_matches_nothing() {
        let (ca, ss) = toy();
        // every residue of 1 aligned to a residue of another kind of element in 2
        let pairs: Vec<_> = (0..5).map(|i| (i, i + 5)).collect();
        let v = topo(&pairs, &ca, &ss, &ca, &ss);
        assert_eq!(v[1], 0.0);
        assert_eq!(v[3], 0.0);
        assert_eq!(v[5], 0.0);
    }
}
