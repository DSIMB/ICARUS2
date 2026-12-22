#!/usr/bin/env python3
"""Homology Classifier 34-Feature Group Ablation (5-Fold Leak-Free CV; Supplementary Note 5).

Matches the production homology classifier (`src/homology.rs`) and the 5-fold leak-free
held-out development evaluation protocol of Supplementary Note 5 (`data/fold_prob/step3/rows.npz`,
`kind.npy`, `groups.json`). Every ablated model is re-fitted from scratch on each fold's
training split (spline knots, standardization mu/sd, SEQ_P0, sequence-fallback spline model,
strict ordinal head, boundary focal weights, and twilight 2-head multinomial model),
excluding every domain linked to held-out fold h by fold, homology, Pfam family/clan, or MMseqs2 hit.
"""
import csv
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln, log_expit, logsumexp
from scipy.stats import binom, rankdata

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ICARUS_BENCHMARK_ROOT", HERE.parents[2]))
STEP2 = ROOT / "data" / "fold_prob" / "step2"
STEP3 = ROOT / "data" / "fold_prob" / "step3"
OUT_DIR = Path(os.environ.get("ICARUS_CONTROLS_OUT", ROOT / "data" / "v221_bench" / "controls"))

GATE_END = 0.05
N_OTHER_FIT = 400_000
PEN_STRICT = 1000.0
PEN_TWILIGHT = 1500.0
PEN_SEQ = 10.0
LEVELS_FP = (0.02, 0.05, 0.1, 1.0)
BOOT_SEED = 20261102
BOOT_DRAWS = 2000

FOLD_NAMES = [
    "lddt_1", "lddt_2", "kept1_b0", "kept1_b1", "kept1_b2", "kept2_b0", "kept2_b1", "kept2_b2",
    "aln_contacts1_b0", "aln_contacts1_b1", "aln_contacts1_b2", "aln_contacts2_b0", "aln_contacts2_b1",
    "aln_contacts2_b2", "all_contacts1_b0", "all_contacts1_b1", "all_contacts1_b2", "all_contacts2_b0",
    "all_contacts2_b1", "all_contacts2_b2", "nb_share_mean_1", "nb_share_low_1", "nb_share_mean_2",
    "nb_share_low_2", "pattern_gap_max_b0", "pattern_gap_max_b1", "pattern_gap_max_b2",
    "pattern_gap_mean_b0", "pattern_gap_mean_b1", "pattern_gap_mean_b2", "core5_pairs", "core5_ident",
]
OTHER = ["gapopen", "alnlen", "n_aligned", "len_q", "len_t", "prob_logodds_260"]
COLS = [f"p{k}" for k in range(17)] + ["gate_kept", "gate_n", "gate_ident"] + FOLD_NAMES + OTHER
C = {c: i for i, c in enumerate(COLS)}

_G = {}


def col(X, name):
    return X[:, C[name]]


def safe_div(a, b):
    return np.where(b > 0, a / np.maximum(b, 1e-300), 0.0)


def fast_roc_auc(y_bin, scores):
    y = np.asarray(y_bin, dtype=bool)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    r = rankdata(scores, method="average")
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fast_pr_auc(y_bin, scores):
    y = np.asarray(y_bin, dtype=np.float64)
    n_pos = y.sum()
    if n_pos <= 0 or n_pos >= len(y):
        return None
    o = np.argsort(-scores, kind="stable")
    ys = y[o]
    ss = scores[o]
    tp = np.cumsum(ys)
    cnt = np.arange(1, len(ys) + 1, dtype=np.float64)
    last = np.r_[ss[1:] != ss[:-1], True]
    tp_g = tp[last]
    cnt_g = cnt[last]
    prec = tp_g / cnt_g
    rec = tp_g / n_pos
    drec = np.diff(np.r_[0.0, rec])
    return float(np.sum(drec * prec))


def extract_group(X, gname):
    if gname == "a":
        return X[:, :17].astype(np.float64)
    if gname == "b1":
        out = []
        for b in range(3):
            k1, k2 = col(X, f"kept1_b{b}").astype(np.float64), col(X, f"kept2_b{b}").astype(np.float64)
            c1, c2 = col(X, f"aln_contacts1_b{b}").astype(np.float64), col(X, f"aln_contacts2_b{b}").astype(np.float64)
            a1, a2 = col(X, f"all_contacts1_b{b}").astype(np.float64), col(X, f"all_contacts2_b{b}").astype(np.float64)
            out.append(safe_div(k1 + k2, c1 + c2))
            out.append(np.minimum(safe_div(k1, a1), safe_div(k2, a2)))
        return np.column_stack(out)
    if gname == "b2":
        m1, m2 = col(X, "nb_share_mean_1").astype(np.float64), col(X, "nb_share_mean_2").astype(np.float64)
        l1, l2 = col(X, "nb_share_low_1").astype(np.float64), col(X, "nb_share_low_2").astype(np.float64)
        return np.column_stack([np.minimum(m1, m2), np.maximum(m1, m2), np.maximum(l1, l2)])
    if gname == "c":
        ratio = np.exp(np.clip(col(X, "p11").astype(np.float64) - col(X, "p10").astype(np.float64), 0.0, 4.0))
        tm_rigid_min = np.minimum(col(X, "p2").astype(np.float64) * ratio, 1.0)
        tm_conn_min = np.minimum(col(X, "p3").astype(np.float64) * ratio, 1.0)
        flex_gain = col(X, "p3").astype(np.float64) - col(X, "p2").astype(np.float64)
        rec_max = []
        for b in range(3):
            k1, k2 = col(X, f"kept1_b{b}").astype(np.float64), col(X, f"kept2_b{b}").astype(np.float64)
            a1, a2 = col(X, f"all_contacts1_b{b}").astype(np.float64), col(X, f"all_contacts2_b{b}").astype(np.float64)
            rec_max.append(np.maximum(safe_div(k1, a1), safe_div(k2, a2)))
        k_lm = (col(X, "kept1_b1").astype(np.float64) + col(X, "kept2_b1").astype(np.float64) +
                col(X, "kept1_b2").astype(np.float64) + col(X, "kept2_b2").astype(np.float64))
        c_lm = (col(X, "aln_contacts1_b1").astype(np.float64) + col(X, "aln_contacts2_b1").astype(np.float64) +
                col(X, "aln_contacts1_b2").astype(np.float64) + col(X, "aln_contacts2_b2").astype(np.float64))
        kept_lm_density = safe_div(k_lm, 2.0 * np.maximum(col(X, "n_aligned").astype(np.float64), 1.0))
        prec_lm = safe_div(k_lm, c_lm)
        return np.column_stack([tm_rigid_min, tm_conn_min, flex_gain, *rec_max, kept_lm_density, prec_lm])
    raise ValueError(gname)


class SplineBasis:
    def __init__(self, F, clamp_cols=(), linear_cols=()):
        self.clamp_cols = set(clamp_cols)
        self.knots = []
        for c in range(F.shape[1]):
            if c in linear_cols:
                self.knots.append(np.array([], dtype=np.float64))
            else:
                self.knots.append(np.unique(np.quantile(F[:, c], [0.005, 0.20, 0.40, 0.60, 0.80, 0.995])))
        raw = self._raw(F, clamp=False)
        self.mu = raw.mean(axis=0)
        self.sd = raw.std(axis=0) + 1e-12

    def _raw(self, F, clamp=True):
        cols = []
        for c, k in enumerate(self.knots):
            x = F[:, c]
            if clamp and c in self.clamp_cols and len(k) > 0:
                x = np.maximum(x, k[0])
            if len(k) < 3:
                cols.append(x[:, None])
                continue
            K = len(k)
            dK = (np.maximum(x - k[K - 2], 0.0) ** 3 - np.maximum(x - k[K - 1], 0.0) ** 3) / (k[K - 1] - k[K - 2])
            parts = [x]
            for i in range(K - 2):
                di = (np.maximum(x - k[i], 0.0) ** 3 - np.maximum(x - k[K - 1], 0.0) ** 3) / (k[K - 1] - k[i])
                parts.append(di - dK)
            cols.append(np.column_stack(parts))
        return np.hstack(cols)

    def transform(self, F, clamp=True):
        return ((self._raw(F, clamp=clamp) - self.mu) / self.sd).astype(np.float32)


def s_exact_scalar(k, n, p0):
    if n == 0 or k == 0:
        return 0.0
    k = min(int(k), int(n))
    n = int(n)
    j = np.arange(k, n + 1, dtype=np.float64)
    t = gammaln(n + 1) - gammaln(j + 1) - gammaln(n - j + 1) + j * math.log(p0) + (n - j) * math.log1p(-p0)
    return float(max(-logsumexp(t), 0.0))


def chance_identity_vec(k, n, p0):
    k = np.rint(k).astype(np.int64)
    n = np.rint(n).astype(np.int64)
    out = np.zeros(len(k), dtype=np.float64)
    m = (k > 0) & (n > 0)
    kk = np.minimum(k[m], n[m])
    nn = n[m]
    with np.errstate(divide="ignore"):
        v = binom.logsf(kk - 1, nn, p0)
    bad = ~np.isfinite(v)
    if bad.any():
        for idx in np.flatnonzero(bad):
            v[idx] = -s_exact_scalar(kk[idx], nn[idx], p0)
    out[m] = np.maximum(-v, 0.0)
    return out


def gate_of(X):
    kept = col(X, "gate_kept").astype(np.float64)
    n = col(X, "gate_n").astype(np.float64)
    return np.where(n >= 7.0, np.clip(1.0 - (kept / np.maximum(n, 1.0)) / GATE_END, 0.0, 1.0), 0.0)


def seq_features(X, p0):
    ident = col(X, "gate_ident").astype(np.float64)
    n_aln = col(X, "gate_n").astype(np.float64)
    lq = col(X, "len_q").astype(np.float64)
    lt = col(X, "len_t").astype(np.float64)
    return np.column_stack([
        chance_identity_vec(ident, n_aln, p0),
        np.log(np.maximum(n_aln, 1.0)),
        np.log(np.minimum(lq, lt)),
        np.log(np.maximum(lq, lt)),
    ])


def ordinal_terms(s, a1, a2, k):
    z1, z2 = s + a1, s + a2
    ls1, ls2 = log_expit(z1), log_expit(z2)
    l0, l2 = log_expit(-z1), ls2
    l1 = ls1 + np.log(-np.expm1(np.minimum(ls2 - ls1, -1e-12)))
    ll = np.where(k == 0, l0, np.where(k == 1, l1, l2))
    p1, p2 = expit(z1), expit(z2)
    d1 = np.where(k == 0, -p1, np.where(k == 1, (1.0 - p1) * p1 / np.maximum(p1 - p2, 1e-300), 0.0))
    d2 = np.where(k == 1, -(1.0 - p2) * p2 / np.maximum(p1 - p2, 1e-300), np.where(k == 2, 1.0 - p2, 0.0))
    return ll, d1, d2


def fit_binary(B, y, w, pen):
    def f(beta):
        eta = beta[0] + (B @ beta[1:].astype(np.float32)).astype(np.float64)
        loss = float((w * (np.logaddexp(0.0, eta) - y * eta)).sum() + 0.5 * pen * (beta[1:] ** 2).sum())
        r = w * (expit(eta) - y)
        grad = np.concatenate([[r.sum()], (B.T @ r.astype(np.float32)).astype(np.float64) + pen * beta[1:]])
        return loss, grad

    b0 = np.zeros(B.shape[1] + 1, dtype=np.float64)
    b0[0] = math.log(max((w * y).sum(), 1e-9) / max((w * (1.0 - y)).sum(), 1e-9))
    return minimize(f, b0, jac=True, method="L-BFGS-B", options={"maxiter": 1500, "gtol": 1e-5, "ftol": 1e-11}).x


def fit_ordinal(B, cls, w, pen, maxiter=500):
    def f(th):
        a1, c, beta = th[0], th[1], th[2:]
        a2 = a1 - math.exp(c)
        s = (B @ beta.astype(np.float32)).astype(np.float64)
        ll, d1, d2 = ordinal_terms(s, a1, a2, cls)
        loss = -(w * ll).sum() + 0.5 * pen * (beta ** 2).sum()
        g1, g2 = -(w * d1), -(w * d2)
        gs = g1 + g2
        ga1 = gs.sum()
        gc = -(g2.sum()) * math.exp(c)
        gb = (B.T @ gs.astype(np.float32)).astype(np.float64) + pen * beta
        return float(loss), np.concatenate([[ga1, gc], gb])

    th0 = np.zeros(B.shape[1] + 2, dtype=np.float64)
    th0[0], th0[1] = -3.0, 0.0
    return minimize(f, th0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "gtol": 1e-5, "ftol": 1e-11}).x


def fit_free(B, cls, w, pen, maxiter=500):
    p = B.shape[1]
    Y1 = (cls == 1).astype(np.float64)
    Y2 = (cls == 2).astype(np.float64)

    def f(th):
        ba, bh = th[:p + 1], th[p + 1:]
        ea = ba[0] + (B @ ba[1:].astype(np.float32)).astype(np.float64)
        eh = bh[0] + (B @ bh[1:].astype(np.float32)).astype(np.float64)
        lse = np.logaddexp(0.0, np.logaddexp(ea, eh))
        loss = -(w * (Y1 * ea + Y2 * eh - lse)).sum() + 0.5 * pen * ((ba[1:] ** 2).sum() + (bh[1:] ** 2).sum())
        pa = np.exp(ea - lse)
        ph = np.exp(eh - lse)
        ra = w * (pa - Y1)
        rh = w * (ph - Y2)
        ga = np.concatenate([[ra.sum()], (B.T @ ra.astype(np.float32)).astype(np.float64) + pen * ba[1:]])
        gh = np.concatenate([[rh.sum()], (B.T @ rh.astype(np.float32)).astype(np.float64) + pen * bh[1:]])
        return float(loss), np.concatenate([ga, gh])

    th0 = np.zeros(2 * (p + 1), dtype=np.float64)
    th0[0], th0[p + 1] = -4.0, -3.0
    return minimize(f, th0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "gtol": 1e-5, "ftol": 1e-11}).x


def evaluate_scores(q_ho, t_ho, k_ho, g_ho, score_ho):
    qi = np.r_[q_ho, t_ho]
    ki = np.r_[k_ho, k_ho]
    sc = np.r_[score_ho, score_ho]

    order = np.lexsort((-(ki == 1).astype(int), -sc, qi))
    qs, ks = qi[order], ki[order]
    first = np.r_[True, qs[1:] != qs[:-1]]
    starts = np.where(first)[0]
    ends = np.r_[starts[1:], len(qs)]

    pq_by_lev = {4: {}, 3: {}, 2: {}}
    for s, e in zip(starts, ends):
        qid = int(qs[s])
        kk = ks[s:e]
        wrong = np.where(kk == 1)[0]
        cut = wrong[0] if len(wrong) else len(kk)
        for lev in (4, 3, 2):
            tot = int((kk == lev).sum())
            if tot:
                pq_by_lev[lev][qid] = float((kk[:cut] == lev).sum() / tot)

    fam = float(np.mean(list(pq_by_lev[4].values())))
    sf = float(np.mean(list(pq_by_lev[3].values())))
    fld = float(np.mean(list(pq_by_lev[2].values())))
    three = float(np.mean([fam, sf, fld]))

    nq = len(starts)
    rel = ki >= 3
    wr = (ki == 1) | (ki == 2)
    o = np.argsort(-sc, kind="stable")
    cw = np.cumsum(wr[o])
    cr = np.cumsum(rel[o])
    n_rel_tot = max(int(rel.sum()), 1)
    strict = {}
    for lv in LEVELS_FP:
        lim = lv * nq
        i = int(np.searchsorted(cw, lim, side="right"))
        strict[str(lv)] = float(cr[i - 1] / n_rel_tot) if i > 0 else 0.0

    valid = k_ho > 0
    kv = k_ho[valid]
    sv = score_ho[valid]
    roc_hom = fast_roc_auc(kv >= 3, sv)
    pr_hom = fast_pr_auc(kv >= 3, sv)
    roc_fold = fast_roc_auc(kv >= 2, sv)
    pr_fold = fast_pr_auc(kv >= 2, sv)

    gv = g_ho[valid]
    gm = gv > 0.0
    n_gated = int(gm.sum())
    n_gated_hom = int((gm & (kv >= 3)).sum())
    n_gated_oth = int((gm & (kv == 1)).sum())
    gated_roc = fast_roc_auc(kv[gm] >= 3, sv[gm]) if (n_gated_hom > 0 and n_gated_oth > 0) else None
    gated_pr = fast_pr_auc(kv[gm] >= 3, sv[gm]) if (n_gated_hom > 0 and n_gated_oth > 0) else None
    gated_fp_ge0 = int((gm & (kv == 1) & (sv >= 0.0)).sum())
    gated_fp_ge2 = int((gm & (kv == 1) & (sv >= 2.0)).sum())
    gated_tp_ge0 = int((gm & (kv >= 3) & (sv >= 0.0)).sum())

    metrics = {
        "family": fam,
        "superfamily": sf,
        "fold": fld,
        "three": three,
        "strict": strict,
        "roc_hom": roc_hom,
        "pr_hom": pr_hom,
        "roc_fold": roc_fold,
        "pr_fold": pr_fold,
        "queries": {"family": len(pq_by_lev[4]), "superfamily": len(pq_by_lev[3]), "fold": len(pq_by_lev[2])},
        "gated": {
            "n_valid_pairs": int(valid.sum()),
            "n_gated_pairs": n_gated,
            "frac_gated": float(n_gated / max(int(valid.sum()), 1)),
            "n_gated_hom": n_gated_hom,
            "n_gated_oth": n_gated_oth,
            "roc_hom": gated_roc,
            "pr_hom": gated_pr,
            "fp_ge0": gated_fp_ge0,
            "fp_ge2": gated_fp_ge2,
            "tp_ge0": gated_tp_ge0,
        },
    }
    return metrics, pq_by_lev


ABLATION_SPECS = [
    ("C0_tm_rigid_max",      "cumulative", "Raw tm_rigid_max (1 feature)",                        (),                      (),                      "raw_tm",        False, 1),
    ("C1_a",                 "cumulative", "(a) Global scores only (17 feat, ordinal)",           ("a",),                  (),                      "strict_only",   False, 17),
    ("C1b_a_b1",             "cumulative", "(a)+(b1) + Conserved 3D contacts (23 feat)",          ("a", "b1"),             (),                      "strict_only",   False, 23),
    ("C2_a_b",               "cumulative", "(a)+(b) + Contacts & burial (26 feat)",               ("a", "b1", "b2"),       (),                      "strict_only",   False, 26),
    ("C3_a_b_c_ord",         "cumulative", "(a)+(b)+(c) + Nested-core in ordinal (34 feat)",      ("a", "b1", "b2", "c"),  (),                      "strict_only",   False, 34),
    ("C4_a_b_c_d",           "cumulative", "(a)+(b)+(c)+(d) + Twilight 2-head & switch",          ("a", "b1", "b2"),       ("a", "b1", "b2", "c"),  "two_regime",    False, 34),
    ("C5_FULL",              "both",       "(a)+(b)+(c)+(d)+(e) FULL production model",           ("a", "b1", "b2"),       ("a", "b1", "b2", "c"),  "two_regime",    True,  34),
    ("LOGO_no_a",            "logo",       "FULL - (a) Drop 17 global scores (17 feat)",          ("b1", "b2"),            ("b1", "b2", "c"),       "two_regime",    True,  17),
    ("LOGO_no_b",            "logo",       "FULL - (b) Drop 9 contacts & burial (25 feat)",       ("a",),                  ("a", "c"),              "two_regime",    True,  25),
    ("LOGO_no_b1",           "logo_sub",   "FULL - (b1) Drop 6 conserved contacts (28 feat)",     ("a", "b2"),             ("a", "b2", "c"),        "two_regime",    True,  28),
    ("LOGO_no_b2",           "logo_sub",   "FULL - (b2) Drop 3 burial features (31 feat)",        ("a", "b1"),             ("a", "b1", "c"),        "two_regime",    True,  31),
    ("LOGO_no_c",            "logo",       "FULL - (c) Drop 8 nested-core features (26 feat)",    ("a", "b1", "b2"),       ("a", "b1", "b2"),       "two_regime",    True,  26),
    ("LOGO_no_d_strict34",   "logo",       "FULL - (d) Drop twilight/switch (strict-34 + gate)",  ("a", "b1", "b2", "c"),  (),                      "strict_only",   True,  34),
    ("LOGO_no_d_strict26",   "logo_sub",   "FULL - (c,d) Strict-26 ordinal + gate (pre-twilight)",("a", "b1", "b2"),       (),                      "strict_only",   True,  26),
    ("LOGO_no_d_twilight34", "logo",       "FULL - (d) Drop strict switch (twilight-34 + gate)",  ("a", "b1", "b2"),       ("a", "b1", "b2", "c"),  "twilight_only", True,  34),
    ("LOGO_no_e",            "logo",       "FULL - (e) Drop tertiary-contact seq gate",           ("a", "b1", "b2"),       ("a", "b1", "b2", "c"),  "two_regime",    False, 34),
]


def run_one_fold(h: int):
    t0 = time.time()
    names = _G["names"]
    q = _G["q"]
    t = _G["t"]
    X = _G["X"]
    kind = _G["kind"]
    w_all = _G["w_all"]
    intrain = _G["intrain"]
    indraw = _G["indraw"]
    grp = _G["grp"]
    linked_h = _G["linked"][h]

    ok = intrain & (kind > 0)
    bad = np.array([n in linked_h for n in names])
    ok &= ~bad[q] & ~bad[t]
    rel = np.where(ok & (kind >= 2))[0]
    oth = np.where(ok & (kind == 1))[0]

    gen = np.random.default_rng(20261027 + h)
    pick_oth = oth if len(oth) <= N_OTHER_FIT else gen.choice(oth, N_OTHER_FIT, replace=False)
    tr = np.concatenate([rel, pick_oth])
    w = np.concatenate([w_all[rel], w_all[pick_oth] * (len(oth) / len(pick_oth))])
    X_tr = X[tr]
    k_tr = kind[tr]
    cls_tr = np.where(k_tr >= 3, 2, np.where(k_tr == 2, 1, 0))

    ho = np.where(indraw[q] & indraw[t] & (grp[q] == h) & (grp[t] == h))[0]
    X_ho = X[ho]
    q_ho, t_ho, k_ho = q[ho], t[ho], kind[ho]

    oth_m = k_tr == 1
    p0 = float((w[oth_m] * col(X_tr[oth_m], "core5_ident")).sum() /
               max((w[oth_m] * col(X_tr[oth_m], "core5_pairs")).sum(), 1.0))
    g_tr = gate_of(X_tr)
    m_seq = (g_tr > 0.0) & (cls_tr != 1)
    F_seq_tr = seq_features(X_tr[m_seq], p0)
    seq_basis = SplineBasis(F_seq_tr, clamp_cols=(1, 2), linear_cols=(0,))
    B_seq_tr = seq_basis.transform(F_seq_tr, clamp=False)
    seq_beta = fit_binary(B_seq_tr, (cls_tr[m_seq] == 2).astype(np.float64), w[m_seq] * g_tr[m_seq], PEN_SEQ)

    g_ho = gate_of(X_ho)
    m_ho = g_ho > 0.0
    seq_ho = np.zeros(len(ho), dtype=np.float64)
    if m_ho.any():
        B_seq_ho = seq_basis.transform(seq_features(X_ho[m_ho], p0), clamp=True)
        seq_ho[m_ho] = seq_beta[0] + (B_seq_ho @ seq_beta[1:].astype(np.float32)).astype(np.float64)

    b_tr = {}
    b_ho = {}
    for gname in ("a", "b1", "b2", "c"):
        F_tr_g = extract_group(X_tr, gname)
        F_ho_g = extract_group(X_ho, gname)
        clamp = (10,) if gname == "a" else ()
        basis = SplineBasis(F_tr_g, clamp_cols=clamp)
        b_tr[gname] = basis.transform(F_tr_g, clamp=False)
        b_ho[gname] = basis.transform(F_ho_g, clamp=True)

    strict_cache = {}
    twilight_cache = {}

    def get_strict(sgroups):
        if sgroups not in strict_cache:
            B_tr = np.hstack([b_tr[g] for g in sgroups])
            B_ho = np.hstack([b_ho[g] for g in sgroups])
            th = fit_ordinal(B_tr, cls_tr, w, PEN_STRICT)
            a2 = th[0] - math.exp(th[1])
            beta = th[2:].astype(np.float32)
            s_tr = (B_tr @ beta).astype(np.float64) + a2
            s_ho = (B_ho @ beta).astype(np.float64) + a2
            strict_cache[sgroups] = (s_tr, s_ho)
        return strict_cache[sgroups]

    def get_twilight(sgroups, tgroups):
        key_tw = (sgroups, tgroups)
        if key_tw not in twilight_cache:
            s0_tr, _ = get_strict(sgroups)
            w_foc = w.copy()
            oth_hard = (k_tr == 1) & (s0_tr >= -4.5)
            w_foc[oth_hard] *= 1.0 + 3.0 * expit(s0_tr[oth_hard] + 3.0)
            w_foc[k_tr == 2] *= 2.5
            w_foc[k_tr == 3] *= 1.5
            w_foc[k_tr == 4] *= 0.6

            B_tr = np.hstack([b_tr[g] for g in tgroups])
            B_ho = np.hstack([b_ho[g] for g in tgroups])
            th = fit_free(B_tr, cls_tr, w_foc, PEN_TWILIGHT)
            p = B_tr.shape[1]
            ba, bh = th[:p + 1], th[p + 1:]
            ea_ho = ba[0] + (B_ho @ ba[1:].astype(np.float32)).astype(np.float64)
            eh_ho = bh[0] + (B_ho @ bh[1:].astype(np.float32)).astype(np.float64)
            twilight_cache[key_tw] = np.logaddexp(ea_ho, eh_ho)
        return twilight_cache[key_tw]

    def apply_gate(lo):
        if m_ho.any():
            lo = lo.copy()
            lo[m_ho] = (1.0 - g_ho[m_ho]) * lo[m_ho] + g_ho[m_ho] * seq_ho[m_ho]
        return lo

    fold_results = {}
    fold_pq = {}
    for cid, fam, label, sgroups, tgroups, mode, use_gate, nfeat in ABLATION_SPECS:
        if mode == "raw_tm":
            lo_ho = col(X_ho, "p2").astype(np.float64)
        elif mode == "strict_only":
            _, lo_ho = get_strict(sgroups)
        elif mode == "twilight_only":
            lo_ho = get_twilight(sgroups, tgroups)
        elif mode == "two_regime":
            _, s_strict = get_strict(sgroups)
            s_fold = get_twilight(sgroups, tgroups)
            w_tw = expit(-(s_strict + 2.0) / 0.6)
            lo_ho = s_strict + w_tw * (np.minimum(s_fold - 1.2, s_strict + 1.8) - s_strict)
        else:
            raise ValueError(mode)

        if use_gate:
            lo_ho = apply_gate(lo_ho)

        assert np.isfinite(lo_ho).all(), f"Non-finite scores in fold {h}, config {cid}"
        metrics, pq_by_lev = evaluate_scores(q_ho, t_ho, k_ho, g_ho, lo_ho)
        fold_results[cid] = metrics
        fold_pq[cid] = pq_by_lev

    print(f"[fold {h}] Completed all {len(ABLATION_SPECS)} configs in {time.time() - t0:.1f}s (p0={p0:.6f})", flush=True)
    return h, p0, int(len(tr)), int(len(ho)), fold_results, fold_pq


def boot_paired_ci(diff, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(BOOT_DRAWS)])
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    t0 = time.time()
    print("=== 34-Feature Group Ablation (5-Fold Leak-Free CV) ===", flush=True)
    z = np.load(STEP3 / "rows.npz")
    names = list(z["names"])
    q = z["q"]
    t = z["t"]
    X = z["X"]
    kind = np.load(STEP3 / "kind.npy")
    if (STEP3 / "topo.npz").exists():
        zt = np.load(STEP3 / "topo.npz")
        kind = np.where(zt["same"], kind, 0)

    gj = json.load(open(STEP3 / "groups.json"))
    grp = np.array([gj["group"].get(n, -1) for n in names])
    linked = {int(g): set(v) for g, v in gj["linked"].items()}
    pos = {n: i for i, n in enumerate(names)}

    key = q.astype(np.int64) * len(names) + t
    order = np.argsort(key)
    w_all = np.zeros(len(q), dtype=np.float64)
    intrain = np.zeros(len(q), dtype=bool)
    tk, tw = [], []
    with open(STEP2 / "train.tsv") as fh:
        for line in fh:
            a, b, _, wt = line.rstrip("\n").split("\t")
            if a == "query":
                continue
            ia = pos[a + ".pdb"] if a + ".pdb" in pos else pos[a]
            ib = pos[b + ".pdb"] if b + ".pdb" in pos else pos[b]
            tk.append(ia * len(names) + ib)
            tw.append(float(wt))
    tk = np.array(tk, dtype=np.int64)
    tw = np.array(tw, dtype=np.float64)
    idx = order[np.searchsorted(key[order], tk)]
    assert (key[idx] == tk).all()
    intrain[idx] = True
    w_all[idx] = tw
    del key, order, tk, tw, idx

    draw = {l.strip() for l in open(STEP2 / "eval.txt") if l.strip()}
    indraw = np.array([n in draw for n in names])

    _G.update(names=names, q=q, t=t, X=X, kind=kind, w_all=w_all,
              intrain=intrain, indraw=indraw, grp=grp, linked=linked)

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=5) as pool:
        outs = pool.map(run_one_fold, range(5))

    outs.sort(key=lambda r: r[0])
    fold_meta = {str(h): {"p0": p0, "train_rows": ntr, "held_out_rows": nho} for h, p0, ntr, nho, _, _ in outs}

    summary = {
        "protocol": "Supplementary Note 5 exact 5-fold leak-free CV (data/fold_prob/step3/rows.npz, groups.json)",
        "refit_mode": "full per-fold refit (spline knots, mu/sd, SEQ_P0, seq model, strict ordinal, focal weights, twilight 2-head)",
        "folds": fold_meta,
        "models": {},
    }

    pooled_pq = {cid: {4: {}, 3: {}, 2: {}} for cid, *_ in ABLATION_SPECS}
    for h, _, _, _, fres, fpq in outs:
        for cid, *_ in ABLATION_SPECS:
            for lev in (4, 3, 2):
                pooled_pq[cid][lev].update(fpq[cid][lev])

    metric_rows = []
    gated_rows = []
    paired_rows = []

    for cid, fam, label, sgroups, tgroups, mode, use_gate, nfeat in ABLATION_SPECS:
        per_fold = {str(h): fres[cid] for h, _, _, _, fres, _ in outs}
        m_fam = float(np.mean([per_fold[str(h)]["family"] for h in range(5)]))
        m_sf = float(np.mean([per_fold[str(h)]["superfamily"] for h in range(5)]))
        m_fld = float(np.mean([per_fold[str(h)]["fold"] for h in range(5)]))
        m_three = float(np.mean([m_fam, m_sf, m_fld]))
        m_strict = {str(lv): float(np.mean([per_fold[str(h)]["strict"][str(lv)] for h in range(5)])) for lv in LEVELS_FP}
        m_roc_hom = float(np.mean([per_fold[str(h)]["roc_hom"] for h in range(5)]))
        m_pr_hom = float(np.mean([per_fold[str(h)]["pr_hom"] for h in range(5)]))
        m_roc_fold = float(np.mean([per_fold[str(h)]["roc_fold"] for h in range(5)]))
        m_pr_fold = float(np.mean([per_fold[str(h)]["pr_fold"] for h in range(5)]))

        p_fam = float(np.mean(list(pooled_pq[cid][4].values())))
        p_sf = float(np.mean(list(pooled_pq[cid][3].values())))
        p_fld = float(np.mean(list(pooled_pq[cid][2].values())))
        p_three = float(np.mean([p_fam, p_sf, p_fld]))

        g_tot = sum(per_fold[str(h)]["gated"]["n_valid_pairs"] for h in range(5))
        g_n = sum(per_fold[str(h)]["gated"]["n_gated_pairs"] for h in range(5))
        g_hom = sum(per_fold[str(h)]["gated"]["n_gated_hom"] for h in range(5))
        g_oth = sum(per_fold[str(h)]["gated"]["n_gated_oth"] for h in range(5))
        g_fp0 = sum(per_fold[str(h)]["gated"]["fp_ge0"] for h in range(5))
        g_fp2 = sum(per_fold[str(h)]["gated"]["fp_ge2"] for h in range(5))
        g_tp0 = sum(per_fold[str(h)]["gated"]["tp_ge0"] for h in range(5))
        g_rocs = [per_fold[str(h)]["gated"]["roc_hom"] for h in range(5) if per_fold[str(h)]["gated"]["roc_hom"] is not None]
        g_prs = [per_fold[str(h)]["gated"]["pr_hom"] for h in range(5) if per_fold[str(h)]["gated"]["pr_hom"] is not None]

        summary["models"][cid] = {
            "family_type": fam, "label": label, "n_features": nfeat,
            "strict_groups": list(sgroups), "twilight_groups": list(tgroups),
            "mode": mode, "use_gate": use_gate,
            "fold_mean": {
                "family": m_fam, "superfamily": m_sf, "fold": m_fld, "three": m_three,
                "strict": m_strict,
                "roc_hom": m_roc_hom, "pr_hom": m_pr_hom, "roc_fold": m_roc_fold, "pr_fold": m_pr_fold,
            },
            "pooled_query_mean": {"family": p_fam, "superfamily": p_sf, "fold": p_fld, "three": p_three},
        }

        metric_rows.append({
            "id": cid, "table": fam, "label": label, "n_features": nfeat, "mode": mode, "use_gate": str(use_gate),
            "family": f"{m_fam:.6f}", "superfamily": f"{m_sf:.6f}", "fold": f"{m_fld:.6f}", "three_mean": f"{m_three:.6f}",
            "strict_0.02": f"{m_strict['0.02']:.6f}", "strict_0.05": f"{m_strict['0.05']:.6f}",
            "strict_0.1": f"{m_strict['0.1']:.6f}", "strict_1.0": f"{m_strict['1.0']:.6f}",
            "roc_hom": f"{m_roc_hom:.6f}", "pr_hom": f"{m_pr_hom:.6f}",
            "roc_fold": f"{m_roc_fold:.6f}", "pr_fold": f"{m_pr_fold:.6f}",
            "pooled_family": f"{p_fam:.6f}", "pooled_superfamily": f"{p_sf:.6f}",
            "pooled_fold": f"{p_fld:.6f}", "pooled_three": f"{p_three:.6f}",
        })

        gated_rows.append({
            "id": cid, "label": label, "use_gate": str(use_gate),
            "n_valid_pairs": g_tot, "n_gated_pairs": g_n, "frac_gated_pct": f"{100.0*g_n/max(g_tot,1):.4f}",
            "n_gated_hom": g_hom, "n_gated_oth": g_oth,
            "gated_roc_hom": f"{float(np.mean(g_rocs)):.6f}" if g_rocs else "NA",
            "gated_pr_hom": f"{float(np.mean(g_prs)):.6f}" if g_prs else "NA",
            "gated_fp_prob_ge_0.5": g_fp0, "gated_fp_prob_ge_0.88": g_fp2, "gated_tp_prob_ge_0.5": g_tp0,
        })

    full_id = "C5_FULL"
    comparisons = [(cid, full_id, "vs_FULL") for cid, *_ in ABLATION_SPECS if cid != full_id]
    cum_chain = ["C0_tm_rigid_max", "C1_a", "C1b_a_b1", "C2_a_b", "C3_a_b_c_ord", "C4_a_b_c_d", "C5_FULL"]
    for a, b in zip(cum_chain[:-1], cum_chain[1:]):
        comparisons.append((b, a, "step_gain"))

    for target_id, base_id, ctype in comparisons:
        for lev, lname in [(4, "family"), (3, "superfamily"), (2, "fold")]:
            qids = sorted(pooled_pq[base_id][lev].keys())
            va = np.array([pooled_pq[target_id][lev][q] for q in qids])
            vb = np.array([pooled_pq[base_id][lev][q] for q in qids])
            dm, lo, hi = boot_paired_ci(va - vb, seed=BOOT_SEED)
            fm_diff = summary["models"][target_id]["fold_mean"][lname] - summary["models"][base_id]["fold_mean"][lname]
            paired_rows.append({
                "comparison_type": ctype, "model": target_id, "baseline": base_id, "level": lname,
                "n_queries": len(qids), "fold_mean_delta": f"{fm_diff:+.6f}",
                "pooled_mean_delta": f"{dm:+.6f}", "ci95_lo": f"{lo:+.6f}", "ci95_hi": f"{hi:+.6f}",
                "sig_95": str((lo > 0.0) or (hi < 0.0)),
            })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, rows in [
        ("feature_ablation_metrics.tsv", metric_rows),
        ("feature_ablation_paired.tsv", paired_rows),
        ("feature_ablation_gated_stratum.tsv", gated_rows),
    ]:
        with open(OUT_DIR / fname, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
            w.writeheader()
            w.writerows(rows)

    (OUT_DIR / "feature_ablation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved feature-ablation outputs to {OUT_DIR} in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
