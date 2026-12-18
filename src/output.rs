//! Result formatting: TSV records, text reports and superposed models.

use std::fmt::Write as _;
use std::io::Write;

use crate::align::{Alignment, Mode, PairResult};
use crate::evalue::{self, Significance};
use crate::geom::dist;
use crate::prep::Prepared;
use crate::tm;

/// Per-pair summary statistics of an alignment.
pub struct Stats {
    pub tm_min: f64,
    pub tm_q: f64,
    pub tm_t: f64,
    pub n_aligned: usize,
    pub n_core: usize,
    pub rmsd_core: f64,
    pub seq_id: f64,
}

/// `moving` is the segmented protein of the alignment, `fixed` the other one.
pub fn stats(aln: &Alignment, moving: &Prepared, fixed: &Prepared, lnorm: usize) -> Stats {
    let (lq, lt) = (moving.len(), fixed.len());
    let (i0, iq, it) = (
        1.0 / tm::d0(lnorm).powi(2),
        1.0 / tm::d0(lq).powi(2),
        1.0 / tm::d0(lt).powi(2),
    );
    let (mut s0, mut sq, mut st, mut rms, mut ncore, mut ident) =
        (0.0, 0.0, 0.0, 0.0, 0usize, 0usize);
    for (k, &(i, j)) in aln.pairs.iter().enumerate() {
        let seg = &aln.segs[aln.pair_seg[k] as usize];
        let x = seg.tr.apply(&moving.s.ca[i as usize]);
        let d = dist(&x, &fixed.s.ca[j as usize]);
        let d2 = d * d;
        s0 += tm::kernel(d2, i0);
        sq += tm::kernel(d2, iq);
        st += tm::kernel(d2, it);
        if d <= 5.0 {
            rms += d2;
            ncore += 1;
            if moving.s.seq[i as usize] == fixed.s.seq[j as usize] {
                ident += 1;
            }
        }
    }
    Stats {
        tm_min: s0 / lnorm as f64,
        tm_q: sq / lq as f64,
        tm_t: st / lt as f64,
        n_aligned: aln.pairs.len(),
        n_core: ncore,
        rmsd_core: if ncore > 0 {
            (rms / ncore as f64).sqrt()
        } else {
            0.0
        },
        seq_id: if ncore > 0 {
            ident as f64 / ncore as f64
        } else {
            0.0
        },
    }
}

/// Length of the hit of `aln` (all bodies, or the bodies `segs`): the smaller
/// of its residues in bodies and of the rigid residues spanned by their
/// aligned partners (one span per body, overlaps counted once). At least 1.
pub fn hit_len(aln: &Alignment, segs: Option<&[usize]>) -> usize {
    let keep = |s: usize| segs.is_none_or(|v| v.contains(&s));
    let mut span: Vec<Option<(u32, u32)>> = vec![None; aln.segs.len()];
    for (&(_, j), &s) in aln.pairs.iter().zip(&aln.pair_seg) {
        let x = &mut span[s as usize];
        *x = Some(x.map_or((j, j), |(a, b)| (a.min(j), b.max(j))));
    }
    let peeled: usize = (0..aln.segs.len())
        .filter(|&s| keep(s))
        .map(|s| aln.segs[s].qe + 1 - aln.segs[s].qs)
        .sum();
    let mut iv: Vec<(u32, u32)> = (0..aln.segs.len())
        .filter(|&s| keep(s))
        .filter_map(|s| span[s])
        .collect();
    iv.sort_unstable();
    let (mut rigid, mut end) = (0usize, None::<u32>);
    for (a, b) in iv {
        let a = end.map_or(a, |e| a.max(e + 1));
        if b >= a {
            rigid += (b - a + 1) as usize;
            end = Some(b);
        }
    }
    peeled.min(rigid).max(1)
}

/// Length that normalises the headline TM-scores of `aln` and whose d0 scales
/// them: the mode's scale length (shorter chain, or the chain aligned end to
/// end), or in local mode the hit (`hit_len`).
pub fn headline_len(r: &PairResult, aln: &Alignment, segs: Option<&[usize]>) -> usize {
    if r.mode == Mode::Local {
        hit_len(aln, segs)
    } else {
        r.lnorm
    }
}

/// The pairs of the bodies `segs` only.
fn restrict(aln: &Alignment, segs: &[usize]) -> Alignment {
    let (pairs, pair_seg) = aln
        .pairs
        .iter()
        .zip(&aln.pair_seg)
        .filter(|(_, s)| segs.contains(&(**s as usize)))
        .map(|(p, s)| (*p, *s))
        .unzip();
    Alignment {
        segs: aln.segs.clone(),
        order: aln.order.clone(),
        pairs,
        pair_seg,
        raw: 0.0,
    }
}

/// Rigid TM-score with the headline normalisation of the mode (shorter chain
/// in global mode).
pub fn tm_rigid(r: &PairResult, a: &Prepared, b: &Prepared) -> f64 {
    if r.mode == Mode::Local {
        let (rmv, rfx) = if r.rigid_reversed { (b, a) } else { (a, b) };
        stats(&r.rigid, rmv, rfx, hit_len(&r.rigid, None)).tm_min
    } else {
        r.tm_rigid()
    }
}

/// Rigid alignment of the mode normalised by the shorter chain, with its d0
/// (`tm_rigid` in global mode): comparable across modes.
pub fn tm_rigid_min(r: &PairResult, a: &Prepared, b: &Prepared) -> f64 {
    if r.mode == Mode::Global {
        return r.tm_rigid();
    }
    let (rmv, rfx) = if r.rigid_reversed { (b, a) } else { (a, b) };
    stats(&r.rigid, rmv, rfx, a.len().min(b.len())).tm_min
}

/// Segment description "qstart-qend:tstart-tend" in author numbering.
pub fn segments_string(aln: &Alignment, moving: &Prepared, fixed: &Prepared) -> String {
    bodies_string(aln, &aln.order, moving, fixed)
}

/// Like `segments_string`, for the bodies `idx` of the alignment, in that order.
pub fn bodies_string(
    aln: &Alignment,
    idx: &[usize],
    moving: &Prepared,
    fixed: &Prepared,
) -> String {
    let mut out = String::new();
    for &si in idx {
        let sg = &aln.segs[si];
        let tj: Vec<u32> = aln
            .pairs
            .iter()
            .zip(&aln.pair_seg)
            .filter(|(_, &s)| s as usize == si)
            .map(|(p, _)| p.1)
            .collect();
        if !out.is_empty() {
            out.push(',');
        }
        let (a, b) = (moving.s.resid[sg.qs], moving.s.resid[sg.qe]);
        if tj.is_empty() {
            let _ = write!(out, "{a}-{b}:-");
        } else {
            let (lo, hi) = (
                *tj.iter().min().unwrap() as usize,
                *tj.iter().max().unwrap() as usize,
            );
            let _ = write!(out, "{a}-{b}:{}-{}", fixed.s.resid[lo], fixed.s.resid[hi]);
        }
    }
    out
}

pub const TSV_HEADER: &str =
    "query\ttarget\tlen_q\tlen_t\ttm_flex\ttm_flex_q\ttm_flex_t\ttm_rigid\ttm_rigid_max\ttm_conn\tn_conn\tn_bodies\tn_aligned\tn_core\trmsd_core\tseq_id\tpeeled\tbodies\tconn_peeled\tconn_bodies";

/// Rigid TM-score normalised by the longer chain (the homology score).
pub fn tm_rigid_max(r: &PairResult, a: &Prepared, b: &Prepared) -> f64 {
    let (rmv, rfx) = if r.rigid_reversed { (b, a) } else { (a, b) };
    let rst = stats(&r.rigid, rmv, rfx, r.lnorm);
    if rmv.len() >= rfx.len() {
        rst.tm_q
    } else {
        rst.tm_t
    }
}

/// The connected solution scored by `tm_conn`; when no multi-body run beats
/// the rigid superposition, that superposition is the connected solution.
pub struct ConnSolution {
    pub tm: f64,
    pub n: usize,
    pub peeled: u8,
    pub bodies: String,
    /// TM-score gained over the rigid solution with the same normalisation:
    /// `tm_conn - tm_rigid_max` in global mode, `tm_conn - tm_rigid` in
    /// gloloc and locglo; in local mode both normalised by the connected hit.
    pub gain: f64,
    /// Kernel sum of the reported solution at the connected scale (d0 of the
    /// longer chain in global mode, the mode's scale otherwise).
    pub raw: f64,
}

/// In global mode the connected run is normalised by the longer chain and
/// falls back to `tm_rigid_max`; in gloloc and locglo it has the headline
/// normalisation of the mode and falls back to `tm_rigid`. In local mode, hits
/// of different sizes compete by kernel sum (one fixed d0), and each is
/// reported normalised by its own hit.
pub fn conn_solution(r: &PairResult, a: &Prepared, b: &Prepared) -> ConnSolution {
    let (cm, cf) = if r.conn_reversed { (b, a) } else { (a, b) };
    let (rm, rf) = if r.rigid_reversed { (b, a) } else { (a, b) };
    let (tm_conn, tm_base, wins) = match r.mode {
        Mode::Global => {
            let base = tm_rigid_max(r, a, b);
            (r.tm_conn(), base, r.tm_conn() > base)
        }
        Mode::Gloloc | Mode::Locglo => {
            let (tc, base) = (r.conn.raw / r.lnorm as f64, tm_rigid(r, a, b));
            (tc, base, tc > base)
        }
        Mode::Local => {
            let len = hit_len(&r.conn.aln, Some(&r.conn.segs));
            let tc = stats(&restrict(&r.conn.aln, &r.conn.segs), cm, cf, len).tm_min;
            // the rigid solution on the connected hit's normalisation
            let base = stats(&r.rigid, rm, rf, len).tm_min;
            (tc, base, r.conn.raw > r.rigid.raw)
        }
    };
    if !r.conn.segs.is_empty() && wins {
        ConnSolution {
            tm: tm_conn,
            n: r.conn.segs.len(),
            peeled: if r.conn_reversed { 2 } else { 1 },
            bodies: bodies_string(&r.conn.aln, &r.conn.segs, cm, cf),
            gain: tm_conn - tm_base,
            raw: r.conn.raw,
        }
    } else {
        let tm = if r.mode == Mode::Local {
            tm_rigid(r, a, b)
        } else {
            tm_base
        };
        ConnSolution {
            tm,
            n: 1,
            peeled: if r.rigid_reversed { 2 } else { 1 },
            bodies: segments_string(&r.rigid, rm, rf),
            gain: if r.mode == Mode::Global {
                tm - tm_base
            } else {
                0.0
            },
            raw: if r.mode == Mode::Global {
                tm_base * r.len1.max(r.len2) as f64
            } else {
                r.rigid.raw
            },
        }
    }
}

/// Significance of the alignment: `evalue::significance` of the kernel sums
/// of the rigid and the connected solutions.
pub fn significance(r: &PairResult, a: &Prepared, b: &Prepared) -> Significance {
    let raw_conn = conn_solution(r, a, b).raw;
    evalue::significance(
        r.mode,
        &a.descriptors(),
        &b.descriptors(),
        r.rigid.raw,
        raw_conn,
    )
}

/// The 17 features of the probability of homology (`homology`), in the order of `homology_coef::FEATURES`, each
/// as the column it was learned from: `pvalue_model` and `pvalue_model_conn` (the ln of the
/// P-values of the null model before its recalibration, `Significance::ln_p_model`, floored at 1e-300),
/// `tm_rigid_max`, `tm_conn`, `seq_id`, `fident`, `n_core` over the shorter length, `rmsd_core`, the smaller and
/// the larger of `qcov` and `tcov`, the ln of the shorter and of the longer length, the shares of the aligned
/// pairs of the rigid solution closer than 1, 2 and 4 A, `n_bodies` and `n_indels`. `sc`: the scores of the
/// summary (`summary::build`, which computes them as the TSV columns are), with `fident` and `n_indels`. The
/// larger coverage is `n_core` over the shorter length too: the model learned that number twice. `ia`, `ib`: the
/// contact and neighbour lists of `a` and `b` (`fold_inputs::StructInputs::of` their C-alpha atoms).
pub fn homology_features(
    r: &PairResult,
    a: &Prepared,
    b: &Prepared,
    sc: &crate::summary::Scores,
    fident: f64,
    n_indels: usize,
    pairs: &[(usize, usize)],
    (ia, ib): (
        &crate::fold_inputs::StructInputs,
        &crate::fold_inputs::StructInputs,
    ),
) -> [f64; crate::homology::N_FEATURES] {
    let (lq, lt) = (a.len() as f64, b.len() as f64);
    let (short, long) = (lq.min(lt), lq.max(lt));
    // the distances of the aligned pairs of the rigid solution, counted in 0.5 A bins as the training data were
    let (rmv, rfx) = if r.rigid_reversed { (b, a) } else { (a, b) };
    let mut under = [0usize; 3];
    for (k, &(i, j)) in r.rigid.pairs.iter().enumerate() {
        let seg = &r.rigid.segs[r.rigid.pair_seg[k] as usize];
        let bin =
            (dist(&seg.tr.apply(&rmv.s.ca[i as usize]), &rfx.s.ca[j as usize]) / 0.5) as usize;
        for (u, top) in under.iter_mut().zip([2, 4, 8]) {
            *u += usize::from(bin < top);
        }
    }
    let n = (r.rigid.pairs.len() as f64).max(1.0);
    let floor = crate::homology::LN_P_FLOOR;

    // Feed the fixed linear-tail `ln_p_model` features that `homology_coef` was trained on.
    let [m0, m1] =
        crate::evalue::ln_p_model_v22(&a.descriptors(), &b.descriptors(), r.rigid.raw, sc.raw_conn);
    let p0 = m0.max(floor);
    let p1 = m1.max(floor);
    let p2 = sc.tm_rigid_max;
    let p3 = sc.tm_conn;
    let p4 = sc.seq_id;
    let p5 = fident;
    let p6 = sc.n_core as f64 / short;
    let p7 = sc.rmsd_core;
    let p8 = sc.qcov.min(sc.tcov);
    let p9 = sc.qcov.max(sc.tcov);
    let p10 = short.ln();
    let p11 = long.ln();
    let p12 = under[0] as f64 / n;
    let p13 = under[1] as f64 / n;
    let p14 = under[2] as f64 / n;
    let p15 = r.flex.segs.len() as f64;
    let p16 = n_indels as f64;

    // Contact & neighborhood features from the aligned pairs (values 2..24 of `fold_inputs::from_pairs`, from the
    // per-structure inputs)
    let mut v = [0.0; 24];
    v[2..].copy_from_slice(&crate::fold_inputs::prob_values(pairs, &b.s.ca, ia, ib));
    let safe_div = |num: f64, den: f64| if den > 0.0 { num / den } else { 0.0 };

    // 6 kept-contact features
    let mut f_kept = [0.0; 6];
    for band_idx in 0..3 {
        let k1 = v[2 + band_idx];
        let k2 = v[5 + band_idx];
        let c1 = v[8 + band_idx];
        let c2 = v[11 + band_idx];
        let a1 = v[14 + band_idx];
        let a2 = v[17 + band_idx];
        f_kept[2 * band_idx] = safe_div(k1 + k2, c1 + c2);
        f_kept[2 * band_idx + 1] = safe_div(k1, a1).min(safe_div(k2, a2));
    }

    // 3 neighborhood features
    let m1 = v[20];
    let l1 = v[21];
    let m2 = v[22];
    let l2 = v[23];
    let nb_share_mean_min = m1.min(m2);
    let nb_share_mean_max = m1.max(m2);
    let nb_share_low_max = l1.max(l2);

    // 8 Russian-Doll core containment and core density features
    let ratio = ((p11 - p10).clamp(0.0, 4.0)).exp();
    let tm_rigid_min = (p2 * ratio).min(1.0);
    let tm_conn_min = (p3 * ratio).min(1.0);
    let flex_gain = p3 - p2;

    let mut core_rec_max = [0.0; 3];
    for band_idx in 0..3 {
        let k1 = v[2 + band_idx];
        let k2 = v[5 + band_idx];
        let a1 = v[14 + band_idx];
        let a2 = v[17 + band_idx];
        core_rec_max[band_idx] = safe_div(k1, a1).max(safe_div(k2, a2));
    }

    let k_lm = v[3] + v[6] + v[4] + v[7]; // kept1_b1 + kept2_b1 + kept1_b2 + kept2_b2
    let c_lm = v[9] + v[12] + v[10] + v[13]; // aln_contacts1_b1 + aln_contacts2_b1 + aln_contacts1_b2 + aln_contacts2_b2
    let n_aln = (pairs.len() as f64).max(1.0);
    let kept_lm_density = safe_div(k_lm, 2.0 * n_aln);
    let prec_lm = safe_div(k_lm, c_lm);

    [
        p0,
        p1,
        p2,
        p3,
        p4,
        p5,
        p6,
        p7,
        p8,
        p9,
        p10,
        p11,
        p12,
        p13,
        p14,
        p15,
        p16,
        f_kept[0],
        f_kept[1],
        f_kept[2],
        f_kept[3],
        f_kept[4],
        f_kept[5],
        nb_share_mean_min,
        nb_share_mean_max,
        nb_share_low_max,
        tm_rigid_min,
        tm_conn_min,
        flex_gain,
        core_rec_max[0],
        core_rec_max[1],
        core_rec_max[2],
        kept_lm_density,
        prec_lm,
    ]
}

/// The 20 core alignment fields of the TSV record (`TSV_HEADER`).
pub fn legacy_fields(r: &PairResult, a: &Prepared, b: &Prepared) -> [String; 20] {
    let (mv, fx) = if r.reversed { (b, a) } else { (a, b) };
    let st = stats(&r.flex, mv, fx, headline_len(r, &r.flex, None));
    let (tm_q, tm_t) = if r.reversed {
        (st.tm_t, st.tm_q)
    } else {
        (st.tm_q, st.tm_t)
    };
    let c = conn_solution(r, a, b);
    [
        a.s.name.clone(),
        b.s.name.clone(),
        a.len().to_string(),
        b.len().to_string(),
        format!("{:.4}", st.tm_min),
        format!("{tm_q:.4}"),
        format!("{tm_t:.4}"),
        format!("{:.4}", tm_rigid(r, a, b)),
        format!("{:.4}", tm_rigid_max(r, a, b)),
        format!("{:.4}", c.tm),
        c.n.to_string(),
        r.flex.segs.len().to_string(),
        st.n_aligned.to_string(),
        st.n_core.to_string(),
        format!("{:.2}", st.rmsd_core),
        format!("{:.3}", st.seq_id),
        (if r.reversed { 2 } else { 1 }).to_string(),
        segments_string(&r.flex, mv, fx),
        c.peeled.to_string(),
        c.bodies,
    ]
}

pub fn tsv_line(r: &PairResult, a: &Prepared, b: &Prepared) -> String {
    legacy_fields(r, a, b).join("\t")
}

/// Per-body superpositions in target order, `;`-separated; each body is
/// "r11,r12,r13,r21,r22,r23,r31,r32,r33,t1,t2,t3" mapping the peeled
/// structure onto the rigid one (x' = R x + t).
pub fn transforms_string(aln: &Alignment) -> String {
    aln.order
        .iter()
        .map(|&si| {
            let tr = &aln.segs[si].tr;
            let mut v: Vec<String> = Vec::with_capacity(12);
            for row in &tr.r {
                for x in row {
                    v.push(format!("{x:.5}"));
                }
            }
            for x in &tr.t {
                v.push(format!("{x:.3}"));
            }
            v.join(",")
        })
        .collect::<Vec<_>>()
        .join(";")
}

/// Write the moved (segmented) structure after flexible superposition, its
/// residues in target order (as ICARUS does). Requires structures read with
/// all atoms.
pub fn write_moved_pdb(
    w: &mut dyn Write,
    aln: &Alignment,
    moving: &Prepared,
) -> std::io::Result<()> {
    let s = &moving.s;
    crate::formats::pdb::validate(s)?;
    if aln.segs.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "cannot write superposed PDB: alignment has no aligned bodies",
        ));
    }
    let mut seg_of = vec![usize::MAX; s.len()];
    for (si, sg) in aln.segs.iter().enumerate() {
        for x in seg_of.iter_mut().take(sg.qe + 1).skip(sg.qs) {
            *x = si;
        }
    }
    let mut res_order: Vec<usize> = Vec::with_capacity(s.len());
    for &si in &aln.order {
        res_order.extend(aln.segs[si].qs..=aln.segs[si].qe);
    }
    // atom ranges per residue
    let mut first = vec![usize::MAX; s.len()];
    let mut count = vec![0usize; s.len()];
    for (k, a) in s.atoms.iter().enumerate() {
        let r = a.res as usize;
        if first[r] == usize::MAX {
            first[r] = k;
        }
        count[r] += 1;
    }
    let chain = s.chain.chars().next().unwrap_or('A');
    let mut serial = 1;
    for &r in &res_order {
        let tr = &aln.segs[seg_of[r]].tr;
        let atoms: Vec<(String, [u8; 2], [f64; 3], f32)> = if first[r] == usize::MAX {
            vec![(" CA ".to_string(), *b" C", s.ca[r], 0.0)]
        } else {
            s.atoms[first[r]..first[r] + count[r]]
                .iter()
                .map(|a| {
                    (
                        String::from_utf8_lossy(&a.name).to_string(),
                        a.element,
                        a.xyz,
                        a.bfactor,
                    )
                })
                .collect()
        };
        for (name, el, xyz, b) in atoms {
            let x = tr.apply(&xyz);
            crate::formats::pdb::validate_coord(&s.name, &x)?;
            writeln!(
                w,
                "ATOM  {:>5} {:<4} {:>3} {}{:>4}{}   {:>8.3}{:>8.3}{:>8.3}{:>6.2}{:>6.2}          {}",
                serial % 100000,
                name,
                String::from_utf8_lossy(&s.resn[r]),
                chain,
                s.resid[r].num,
                s.resid[r].icode as char,
                x[0],
                x[1],
                x[2],
                1.0,
                b,
                String::from_utf8_lossy(&el)
            )?;
            serial += 1;
        }
    }
    writeln!(w, "TER")?;
    writeln!(w, "END")
}

/// ICARUS evaluation of two superposed coordinate sets: optimal
/// sequential alignment without gap cost (search d0 of the shortest
/// chain), then measures on the aligned pairs: TM-score normalised by `len`
/// (default: shortest chain), and on request (`Measures`) the TM-score by each
/// chain, GDT_TS and GDT_HA normalised like the TM-score, and the RMSD and
/// sequence identity of the pairs within 5 Å. A measure not requested is NaN
/// (or None, or 0 for `n_close`).
pub struct ScoreResult {
    pub tm: f64,
    pub tm_search: f64,
    pub n_aligned: usize,
    /// TM-score normalised by the length of structure 1, then of structure 2.
    pub tm_by: [f64; 2],
    /// GDT_TS (1, 2, 4, 8 Å) and GDT_HA (0.5, 1, 2, 4 Å), in %.
    pub gdt_ts: f64,
    pub gdt_ha: f64,
    /// Aligned pairs within `CLOSE` Å, and their RMSD (None when there is none).
    pub n_close: usize,
    pub rmsd_close: Option<f64>,
    /// Identical residues among all aligned pairs and among the close ones, in %
    /// (X, an unknown residue, is identical to nothing).
    pub identity: Option<f64>,
    pub identity_close: Option<f64>,
    pub pairs: Vec<(u32, u32, f64)>,
}

/// The measures `score_superposed` computes beyond the TM-score (each costs a
/// pass over the aligned pairs, little next to the alignment itself).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Measures {
    /// TM-score by the length of each structure.
    pub by_chain: bool,
    /// GDT_TS and GDT_HA.
    pub gdt: bool,
    /// Pairs within 5 Å and their RMSD.
    pub close: bool,
    /// Sequence identity (of all pairs, and of the close ones when `close`).
    pub identity: bool,
}

impl Measures {
    pub const ALL: Measures = Measures {
        by_chain: true,
        gdt: true,
        close: true,
        identity: true,
    };
}

/// Distance (Å) under which an aligned pair counts as close (RMSD, identity).
pub const CLOSE: f64 = 5.0;

pub fn score_superposed(
    x: &[[f64; 3]],
    y: &[[f64; 3]],
    seq_x: &[u8],
    seq_y: &[u8],
    len: Option<usize>,
    m: Measures,
) -> ScoreResult {
    let size = x.len().min(y.len());
    let d0s = tm::d0_search(size);
    let mut work = crate::dp::DpWork::default();
    let mut pairs = Vec::new();
    let raw_s = work.align_free(x, y, 1.0 / (d0s * d0s), &mut pairs);
    let l = len.unwrap_or(size);
    let inv = [l, x.len(), y.len()].map(|n| 1.0 / (tm::d0(n) * tm::d0(n)));
    let (ts, ha) = ([1.0, 2.0, 4.0, 8.0], [0.5, 1.0, 2.0, 4.0]);
    let mut out = Vec::with_capacity(pairs.len());
    let mut s = [0.0; 3];
    let (mut n_ts, mut n_ha, mut n_close, mut sq_close, mut same, mut same_close) =
        (0usize, 0usize, 0usize, 0.0, 0usize, 0usize);
    for &(i, j) in &pairs {
        let d = dist(&x[i as usize], &y[j as usize]);
        s[0] += tm::kernel(d * d, inv[0]);
        if m.by_chain {
            s[1] += tm::kernel(d * d, inv[1]);
            s[2] += tm::kernel(d * d, inv[2]);
        }
        if m.gdt {
            n_ts += ts.iter().filter(|&&t| d <= t).count();
            n_ha += ha.iter().filter(|&&t| d <= t).count();
        }
        // identical residues; an unknown residue (X) is identical to nothing
        let eq = m.identity
            && matches!((seq_x.get(i as usize), seq_y.get(j as usize)),
                        (Some(a), Some(b)) if a == b && *a != b'X');
        same += eq as usize;
        if (m.close || m.identity) && d <= CLOSE {
            n_close += 1;
            sq_close += d * d;
            same_close += eq as usize;
        }
        out.push((i, j, d));
    }
    let pct = |n: usize, of: usize| (of > 0).then(|| 100.0 * n as f64 / of as f64);
    let gdt = |n: usize| {
        if m.gdt {
            100.0 * n as f64 / (4 * l.max(1)) as f64
        } else {
            f64::NAN
        }
    };
    ScoreResult {
        tm: s[0] / l as f64,
        tm_search: raw_s / size as f64,
        n_aligned: pairs.len(),
        tm_by: if m.by_chain {
            [s[1] / x.len().max(1) as f64, s[2] / y.len().max(1) as f64]
        } else {
            [f64::NAN; 2]
        },
        gdt_ts: gdt(n_ts),
        gdt_ha: gdt(n_ha),
        n_close: if m.close { n_close } else { 0 },
        rmsd_close: (m.close && n_close > 0).then(|| (sq_close / n_close as f64).sqrt()),
        identity: if m.identity {
            pct(same, pairs.len())
        } else {
            None
        },
        identity_close: if m.identity {
            pct(same_close, n_close)
        } else {
            None
        },
        pairs: out,
    }
}

#[cfg(test)]
mod tests {
    use super::hit_len;

    #[test]
    fn score_of_a_structure_on_itself() {
        let x: Vec<[f64; 3]> = (0..40)
            .map(|i| [3.8 * i as f64, (i % 3) as f64, 0.0])
            .collect();
        let seq = vec![b'A'; 40];
        let r = super::score_superposed(&x, &x, &seq, &seq, None, super::Measures::ALL);
        assert_eq!(r.n_aligned, 40);
        assert!((r.tm - 1.0).abs() < 1e-12 && (r.tm_by[0] - 1.0).abs() < 1e-12);
        assert_eq!((r.gdt_ts, r.gdt_ha, r.n_close), (100.0, 100.0, 40));
        assert_eq!(
            (r.rmsd_close, r.identity, r.identity_close),
            (Some(0.0), Some(100.0), Some(100.0))
        );
        let far: Vec<[f64; 3]> = x.iter().map(|p| [p[0], p[1], p[2] + 1.5]).collect();
        let r = super::score_superposed(&x, &far, &seq, &seq, None, super::Measures::ALL);
        assert_eq!((r.gdt_ts, r.gdt_ha), (75.0, 50.0));
        assert!((r.rmsd_close.unwrap() - 1.5).abs() < 1e-12);
        let t = super::score_superposed(&x, &far, &seq, &seq, None, super::Measures::default());
        assert_eq!(
            (t.tm, t.tm_search, t.n_aligned),
            (r.tm, r.tm_search, r.n_aligned)
        );
        assert!(
            t.gdt_ts.is_nan()
                && t.tm_by[0].is_nan()
                && t.rmsd_close.is_none()
                && t.identity.is_none()
        );
    }
    use crate::align::{Alignment, Segment};
    use crate::geom::Transform;

    fn aln(segs: &[(usize, usize)], pairs: &[(u32, u32, u16)]) -> Alignment {
        Alignment {
            segs: segs
                .iter()
                .map(|&(qs, qe)| Segment {
                    qs,
                    qe,
                    tr: Transform::identity(),
                })
                .collect(),
            order: (0..segs.len()).collect(),
            pairs: pairs.iter().map(|&(i, j, _)| (i, j)).collect(),
            pair_seg: pairs.iter().map(|&(_, _, s)| s).collect(),
            raw: 0.0,
        }
    }

    #[test]
    fn hit_length_is_the_smaller_side() {
        // body 0: residues 0-9 aligned to 100-129 (30 rigid residues spanned)
        let a = aln(&[(0, 9)], &[(0, 100, 0), (9, 129, 0)]);
        assert_eq!(hit_len(&a, None), 10);
        // two bodies on overlapping rigid spans: 10-19 and 15-24 count 15
        let b = aln(
            &[(0, 19), (20, 39)],
            &[(0, 10, 0), (19, 19, 0), (20, 15, 1), (39, 24, 1)],
        );
        assert_eq!(hit_len(&b, None), 15);
        assert_eq!(hit_len(&b, Some(&[1])), 10);
        // no pair at all
        assert_eq!(hit_len(&aln(&[(0, 9)], &[]), None), 1);
    }
}
