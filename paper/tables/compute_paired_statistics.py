#!/usr/bin/env python3
"""Compute the complete 1,762-comparison paired statistical significance and
multiplicity-adjusted analysis (`Paired_Pvalues_FDR` worksheet of `Supplementary_Tables.xlsx`,
`paired_pvalues_fdr.tsv`, and `paired_pvalues_fdr.json`) directly from the primary
per-pair, per-query, and per-family benchmark files.

Benchmark families covered:
  A. Pairwise alignment (13 benchmarks; Fig. 2, Extended Data Fig. 1, Supp. Table 1)
  B. RepeatsDB analogous repeat proteins (5 subsets; Supp. Fig. 1, Supp. Table 2)
  C. Independent search benchmarks, Swiss-Prot 546k & prefilter retention
     (Fig. 3, Extended Data Figs. 4, 5, 8, Supp. Table 5)
  D. Reused search benchmarks: SCOPe40, SCOP40-250, PDB-2025, AlphaFold 200q reranking
     (Fig. 3, Extended Data Figs. 6, 7, 9, Supp. Figs. 2, 4-6, Supp. Table 4)
  E. True leave-out database family tree (Supp. Note 7, Supp. Table 11)
  F. Two-pass exhaustive search on SCOPe40 200q (Supp. Note 8, Supp. Fig. 3)
  G. Multiple structural alignment (4 test sets SP & MSA-LDDT + 3 capability sets;
     Fig. 5, Supp. Table 7)
  H. Multimeric protein complex alignment (FS-MM bench, Heteromers, Two-state 29; Fig. 6e)
  I. Symmetric within-method UPGMA family-tree lifts across all 6 search benchmarks
     (Fig. 3d, Supp. Fig. 8, Supp. Tables 4, 5, 11)
  J. Symmetric tree-versus-tree head-to-head comparisons across all 6 search benchmarks
     (Fig. 3d, Supp. Fig. 8, Supp. Tables 4, 5, 11)
"""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
BENCH_DIR = HERE.parent / "benchmarks"
TREE_BENCH_DIR = BENCH_DIR / "tree_generality"
ROOT = Path(os.environ.get("ICARUS_BENCHMARK_ROOT", HERE.parents[1]))
OUT_DIR = Path(os.environ.get("ICARUS_TABLES_OUT", HERE / "out"))

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(BENCH_DIR / "helpers"))
sys.path.insert(0, str(BENCH_DIR / "leaveout_tree"))
sys.path.insert(0, str(TREE_BENCH_DIR))

import curves  # noqa: E402
import score_leaveout as SL  # noqa: E402
import score_v221 as sv  # noqa: E402

SEED = 20261221
N_PERM_BORDERLINE = 50000
N_PERM_FAR = 5000
N_BOOT_BORDERLINE = 5000
N_BOOT_FAR = 2000
N_BOOT = 5000


# =============================================================================
# Portable path resolution helpers
# =============================================================================
def resolve_pair_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    if (ROOT / raw_path).exists():
        return ROOT / raw_path
    s = str(raw_path)
    if "icarus2_results_v5/" in s:
        tail = s.split("icarus2_results_v5/", 1)[1]
        for cand in (
            ROOT / "data" / "icarus2_results_v5" / tail,
            ROOT.parent.parent / "icarus2_results_v5" / tail,
        ):
            if cand.exists():
                return cand
    for marker in ("/data/", "/report/", "/research/", "/benchmark/"):
        if marker in s:
            rel = s.split(marker, 1)[1]
            cand = ROOT / marker.strip("/") / rel
            if cand.exists():
                return cand
    return p


def resolve_lol_swissprot_paths():
    comp_sp = ROOT / "data" / "v221_bench" / "comp" / "swissprot"
    env4 = os.environ.get("ICARUS_SWISSPROT_LOL4K")
    cands4 = ([Path(env4)] if env4 else []) + [
        comp_sp / "lolalign_max4000.tsv.gz",
        *sorted((ROOT / "research").glob("*/experiments/*lolalign_max4000.tsv.gz")),
        comp_sp / "lolalign.tsv.gz",
    ]
    lol4k = next((p for p in cands4 if p.is_file()), comp_sp / "lolalign.tsv.gz")

    env2 = os.environ.get("ICARUS_SWISSPROT_LOL2K")
    cands2 = ([Path(env2)] if env2 else []) + [
        comp_sp / "lolalign_max2000.tsv.gz",
        *sorted((ROOT / "research").glob("*/backups_legacy_2k/data/v221_bench/comp/swissprot/lolalign.tsv.gz")),
    ]
    lol2k = next((p for p in cands2 if p.is_file() and p.resolve() != lol4k.resolve()), None)
    return lol4k, lol2k


def resolve_legacy_sp2k_npz():
    cands = [
        ROOT / "data" / "v221_bench" / "eval" / "swissprot_perquery_cap2000.npz",
        *sorted((ROOT / "research").glob("*/backups_legacy_2k/data/v221_bench/eval/swissprot_perquery.npz")),
    ]
    return next((p for p in cands if p.is_file()), None)


# =============================================================================
# Core statistical engines
# =============================================================================
def bh_fdr(pvals):
    """Benjamini-Hochberg FDR adjustment preserving NaNs."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    res = np.empty(m)
    res[order] = q
    out[ok] = res
    return out


def holm_adj(pvals):
    """Holm-Bonferroni step-down FWER adjustment preserving NaNs."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * (m - np.arange(m))
    adj = np.maximum.accumulate(adj)
    adj = np.clip(adj, 0.0, 1.0)
    res = np.empty(m)
    res[order] = adj
    out[ok] = res
    return out


def wilcoxon_2sided(diff):
    d = np.asarray(diff, dtype=float)
    nz = d[np.abs(d) > 1e-12]
    n_nz = len(nz)
    if n_nz == 0:
        return 1.0, 0
    has_ties = len(np.unique(np.round(np.abs(nz), 10))) < n_nz
    method = "exact" if (n_nz <= 50 and not has_ties) else "approx"
    try:
        res = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method=method)
        return float(res.pvalue), n_nz
    except Exception:
        res = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method="approx")
        return float(res.pvalue), n_nz


def paired_signflip_p(diff, rng, n_perm=None):
    d = np.asarray(diff, dtype=float)
    nz = d[np.abs(d) > 1e-12]
    m = len(nz)
    if m == 0:
        return 1.0, "exact_zero"
    obs = abs(float(nz.sum()))
    if m <= 16:
        k = 1 << m
        ints = np.arange(k, dtype=np.uint32)[:, None]
        bits = (ints >> np.arange(m, dtype=np.uint32)[None, :]) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        totals = np.abs(signs @ nz)
        ge = int(np.sum(totals >= obs - 1e-12))
        return float(ge / k), f"exact_2^{m}"
    if n_perm is None:
        sd = float(np.std(nz, ddof=1)) if m > 1 else 0.0
        tstat = abs(float(nz.mean())) / (sd / math.sqrt(m)) if sd > 1e-15 else 999.0
        n_perm = N_PERM_BORDERLINE if (tstat <= 4.5) else N_PERM_FAR
    ge = 0
    batch = 2000
    done = 0
    nz32 = nz.astype(np.float32)
    while done < n_perm:
        b = min(batch, n_perm - done)
        signs = np.where(rng.integers(0, 2, size=(b, m), dtype=np.uint8), np.float32(1.0), np.float32(-1.0))
        totals = np.abs(signs @ nz32)
        ge += int(np.sum(totals >= obs - 1e-6))
        done += b
    return float((ge + 1) / (n_perm + 1)), f"mc_{n_perm}"


def paired_boot_ci_and_p(diff, rng, n_boot=None):
    d = np.asarray(diff, dtype=float)
    n = len(d)
    if n == 0 or np.all(np.abs(d) <= 1e-12):
        return 0.0, 0.0, 1.0
    if n_boot is None:
        sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
        tstat = abs(float(d.mean())) / (sd / math.sqrt(n)) if sd > 1e-15 else 999.0
        n_boot = N_BOOT_BORDERLINE if (tstat <= 4.5) else N_BOOT_FAR
    means = np.empty(n_boot, dtype=float)
    batch = 500
    done = 0
    while done < n_boot:
        b = min(batch, n_boot - done)
        idx = rng.integers(0, n, size=(b, n), dtype=np.int32)
        means[done:done + b] = d[idx].mean(axis=1)
        done += b
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_le = (np.sum(means <= 0.0) + 1) / (n_boot + 1)
    p_ge = (np.sum(means >= 0.0) + 1) / (n_boot + 1)
    pval = min(1.0, 2.0 * min(p_le, p_ge))
    return float(lo), float(hi), float(pval)


def cluster_tests(diff, groups, rng, n_perm=None, n_boot=None):
    d = np.asarray(diff, dtype=float)
    g_arr = np.asarray(groups)
    ug, inv = np.unique(g_arr, return_inverse=True)
    G = len(ug)
    sums = np.zeros(G, dtype=float)
    cnts = np.zeros(G, dtype=float)
    np.add.at(sums, inv, d)
    np.add.at(cnts, inv, 1.0)
    means_g = sums / cnts

    cp_p, cp_mode = paired_signflip_p(sums, rng, n_perm=n_perm)
    cw_p, _ = wilcoxon_2sided(means_g)

    if n_boot is None:
        sd_s = float(np.std(sums, ddof=1)) if G > 1 else 0.0
        t_s = abs(float(sums.mean())) / (sd_s / math.sqrt(G)) if sd_s > 1e-15 else 999.0
        n_boot = N_BOOT_BORDERLINE if (t_s <= 4.5) else N_BOOT_FAR
    bmeans = np.empty(n_boot, dtype=float)
    batch = 2000
    done = 0
    while done < n_boot:
        b = min(batch, n_boot - done)
        pick = rng.integers(0, G, size=(b, G))
        bmeans[done:done + b] = sums[pick].sum(axis=1) / cnts[pick].sum(axis=1)
        done += b
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    p_le = (np.sum(bmeans <= 0.0) + 1) / (n_boot + 1)
    p_ge = (np.sum(bmeans >= 0.0) + 1) / (n_boot + 1)
    cb_p = min(1.0, 2.0 * min(p_le, p_ge))
    return G, cp_p, cp_mode, cw_p, float(lo), float(hi), float(cb_p)


def mcnemar_2sided(a_bin, b_bin):
    a = np.asarray(a_bin, dtype=bool)
    b = np.asarray(b_bin, dtype=bool)
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    if n10 + n01 == 0:
        return 1.0, n10, n01
    p = float(stats.binomtest(min(n10, n01), n10 + n01, 0.5, alternative="two-sided").pvalue)
    return p, n10, n01


def paired_ttest_2sided(diff):
    d = np.asarray(diff, dtype=float)
    if len(d) < 2 or np.std(d, ddof=1) < 1e-15:
        return 1.0
    return float(stats.ttest_1samp(d, 0.0).pvalue)


def make_rec(records, table_family, bench_family, benchmark, metric, unit_desc,
             prog_a, prog_b, vals_a, vals_b, rng,
             groups=None, binary_a=None, binary_b=None, note=""):
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    assert len(a) == len(b), f"len mismatch {benchmark} {prog_a} vs {prog_b}: {len(a)} vs {len(b)}"
    n = len(a)
    d = a - b
    mean_a, mean_b = float(a.mean()), float(b.mean())
    diff_abs = float(d.mean())
    diff_med = float(np.median(d))
    diff_rel = (100.0 * diff_abs / mean_b) if abs(mean_b) > 1e-12 else float("nan")

    wp, n_nz = wilcoxon_2sided(d)
    pp, pmode = paired_signflip_p(d, rng)
    tp = paired_ttest_2sided(d)
    blo, bhi, bp = paired_boot_ci_and_p(d, rng)

    n_clusters = ""
    cp_p = np.nan
    cw_p = np.nan
    cblo, cbhi, cbp = np.nan, np.nan, np.nan
    if groups is not None:
        n_clusters, cp_p, _, cw_p, cblo, cbhi, cbp = cluster_tests(d, groups, rng)

    mcn_p = np.nan
    mcn_n10, mcn_n01 = "", ""
    if binary_a is not None and binary_b is not None:
        mcn_p, mcn_n10, mcn_n01 = mcnemar_2sided(binary_a, binary_b)

    primary_p = mcn_p if (binary_a is not None and binary_b is not None) else (pp if n <= 16 else wp)

    records.append({
        "table_family": table_family,
        "bench_family": bench_family,
        "benchmark": benchmark,
        "metric": metric,
        "unit": unit_desc,
        "n": n,
        "n_nonzero": n_nz,
        "n_clusters": n_clusters,
        "prog_a": prog_a,
        "prog_b": prog_b,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "diff_abs": diff_abs,
        "diff_median": diff_med,
        "diff_rel_pct": diff_rel,
        "boot_ci_low": blo,
        "boot_ci_high": bhi,
        "boot_ci_excludes_zero": (blo > 0) or (bhi < 0),
        "wilcoxon_p": wp,
        "perm_signflip_p": pp,
        "perm_mode": pmode,
        "ttest_p": tp,
        "boot_2sided_p": bp,
        "cluster_perm_p": cp_p,
        "cluster_wilcoxon_p": cw_p,
        "cluster_boot_ci_low": cblo,
        "cluster_boot_ci_high": cbhi,
        "cluster_boot_2sided_p": cbp,
        "mcnemar_p": mcn_p,
        "mcnemar_a1_b0": mcn_n10,
        "mcnemar_a0_b1": mcn_n01,
        "primary_p": primary_p,
        "note": note,
    })


# =============================================================================
# Swiss-Prot primary evaluation (computes 4,000-candidate summary & per-query arrays)
# =============================================================================
def build_swissprot_eval(lol_path: Path, out_dir: Path, prefix: str = "swissprot"):
    data_dir = ROOT / "data"
    lab = np.load(data_dir / "evalue" / "next" / "partB" / "labels.npz", allow_pickle=True)
    qn = [str(x) for x in np.load(data_dir / "precluster" / "step2" / "leads" / "truth_B.npz")["names"]]
    qpos = {str(q): k for k, q in enumerate(lab["queries"])}
    tpos = {str(t): k for k, t in enumerate(lab["targets"])}
    rows = [qpos[q] for q in qn]
    nt = len(tpos)
    readings = {"other folds": "R1", "look-alikes": "R2"}
    T = lab["TA"][rows]
    nrel = T.sum(1).astype(float)
    qi = {q: i for i, q in enumerate(qn)}

    def load_sp(path, qcol, tcol, vcol, larger, header="infer", names=None, prob_tb=False):
        d = pd.read_csv(path, sep="\t", header=0 if header == "infer" else None, names=names,
                        dtype=str, keep_default_na=False)
        d = d[d[qcol].astype(str).str.lower() != "query"]
        if "status" in d.columns:
            d = d[d["status"].isin(["ok", ""])]
        if prob_tb:
            v = d["prob"].astype(float) + 1e-6 * d["lolscore"].astype(float)
        else:
            v = d[vcol].replace({"NA": "nan", "": "nan"}).astype(float)
        out_df = pd.DataFrame({"q": d[qcol].map(sv.strip), "t": d[tcol].map(sv.strip), "v": v if larger else -v})
        return out_df[np.isfinite(out_df["v"])]

    ic_dir = ROOT / "data" / "v221_bench" / "icarus" / "swissprot"
    fc_dir = ROOT / "data" / "v221_bench" / "comp" / "swissprot"
    progs = [
        ("ICARUS", lambda: load_sp(ic_dir / "exhaustive.tsv", "query", "target", "prob_logodds", True)),
        ("ICARUS (default)", lambda: load_sp(ic_dir / "default.tsv", "query", "target", "prob_logodds", True)),
        ("ICARUS --fast", lambda: load_sp(ic_dir / "fast.tsv", "query", "target", "prob_logodds", True)),
        ("ICARUS --fast + tree", lambda: load_sp(ic_dir / "fast_tree.tsv", "query", "target", "tree", True)),
        ("ICARUS (default) + tree", lambda: load_sp(ic_dir / "default_tree.tsv", "query", "target", "tree", True)),
        ("ICARUS + tree", lambda: load_sp(ic_dir / "default_tree.tsv", "query", "target", "tree", True)),
        ("ICARUS --exhaustive + tree", lambda: load_sp(ic_dir / "exhaustive_tree.tsv", "query", "target", "tree", True)),
        ("Foldseek", lambda: load_sp(fc_dir / "foldseek.m8.gz", 0, 1, 2, False, header=None, names=list(range(17)))),
        ("Reseek", lambda: load_sp(fc_dir / "reseek.sensitive.fold.tsv.gz", 0, 1, 2, False, header=None, names=[0, 1, 2, 3])),
        ("LoL-align", lambda: load_sp(lol_path, "query", "target", "lolscore", True)),
        ("LoL-align (probability)", lambda: load_sp(lol_path, "query", "target", None, True, prob_tb=True)),
    ]

    out = {"queries": len(qn), "labelled targets": nt, "relatives (TA)": int(nrel.sum()),
           "readings": {}, "sources": {}, "missing": []}
    per = {}
    for name, fn in progs:
        d = fn()
        d = d[d["q"].isin(qi) & d["t"].isin(tpos)]
        R_mat = np.full((len(qn), nt), np.inf)
        ii = d["q"].map(qi).to_numpy()
        jj = d["t"].map(tpos).to_numpy()
        v = d["v"].to_numpy()
        o = np.argsort(v, kind="stable")
        R_mat[ii[o], jj[o]] = -v[o]
        out["sources"][name] = {"labelled_pairs": int(np.isfinite(R_mat).sum()), "rows": int(len(d))}
        for rd, key in readings.items():
            F = lab[key][rows]
            pq = curves.per_query_first_fp(R_mat, T, F, ties=0.5, nrel=nrel)
            prec, rec, _ = curves.pr_curve(R_mat, T, F, nrel=nrel)
            pc, rc = curves.thin_curve(prec, rec)
            out["readings"].setdefault(rd, {})[name] = {
                "mean": float(pq.mean()),
                "interval": list(curves.boot_mean(pq, seed=sv.SEED)[1:]),
                "found_at": {str(x): curves.found_at(R_mat, T, F, x, total=int(nrel.sum())) for x in sv.LEVELS},
                "pr_auc": float(curves.pr_auc(prec, rec)),
                "pr_curve": [[a, b] for a, b in zip(pc, rc)],
                "homologs_before_1fp_total": float((pq * nrel).sum()),
            }
            per[(rd, name)] = pq
        del R_mat

    grp = lab["group"][rows]
    rng = np.random.default_rng(sv.SEED)
    for rd in readings:
        for bname in ("ICARUS", "ICARUS (default)", "ICARUS --fast", "ICARUS + tree",
                      "ICARUS --fast + tree", "ICARUS (default) + tree", "ICARUS --exhaustive + tree"):
            if (rd, bname) not in per:
                continue
            for (r2, name), pq in per.items():
                if r2 != rd or name == bname:
                    continue
                d = per[(rd, bname)] - pq
                out["readings"][rd][name].setdefault("minus", {})[bname] = [float(d.mean())] + sv.boot_paired(d, grp, rng)

    out_dir.mkdir(parents=True, exist_ok=True)
    sp_json = out_dir / f"{prefix}_eval.json"
    sp_npz = out_dir / f"{prefix}_perquery.npz"
    sp_json.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    np.savez_compressed(sp_npz, **{"|".join(k): v for k, v in per.items()})
    return out, sp_npz


# =============================================================================
# Families A - H evaluators
# =============================================================================
def run_family_A(records, rng):
    c_dir = ROOT / "data" / "capabilities"

    def pct(x):
        return 0.0 if x in ("NA", "nan", "", None) else 100.0 * float(x)

    def read_per_pair(paths, col="ref_agreement"):
        out = {}
        for p in paths:
            rp = resolve_pair_path(p)
            with open(rp) as fh:
                for r in csv.DictReader(fh, delimiter="\t"):
                    if r.get("ref_pairs", "x") == "":
                        continue
                    out[(r["query"], r["target"])] = pct(r[col])
        return out

    def load_cases(dirs, key_fn):
        case_of = {}
        for d in dirs:
            lines = (Path(d) / "cases.tsv").read_text().splitlines()[1:]
            for line in lines:
                c = line.split("\t")
                case_of[(c[0], c[1])] = key_fn(c)
        return case_of

    cp_case = load_cases([c_dir / "cp_seq" / "pairwise" / "cp"], lambda c: c[2])
    cp_fam = {r["pair"]: r["family"] for r in csv.DictReader(open(c_dir / "cp_seq" / "pairs.tsv"), delimiter="\t")}
    cp_pair_to_unit = {k: cp_fam[v] for k, v in cp_case.items()}

    b8_case = load_cases([c_dir / "balibase8" / "pairwise" / "cross"], lambda c: c[2])
    b8_pair_to_unit = {k: v.split(".")[0] for k, v in b8_case.items()}

    conf_dirs = [c_dir / "conf_families" / "pairwise" / h / "mismatched" for h in ("dev", "test")]
    conf_case = load_cases(conf_dirs, lambda c: (c[2], c[3]))
    conf_kept = {(r["seed"], r["homologue"]): r["seed"]
                 for r in csv.DictReader(open(c_dir / "conf_families" / "references.tsv"), delimiter="\t")
                 if r["status"] == "kept"}
    conf_pair_to_unit = {k: conf_kept[v] for k, v in conf_case.items() if v in conf_kept}

    def aggregate_units(pair_vals, pair_to_unit, units):
        g = defaultdict(list)
        for pair, u in pair_to_unit.items():
            g[u].append(pair_vals.get(pair, 0.0))
        return np.array([float(np.mean(g[u])) for u in units], dtype=float)

    v_rows = (
        list(csv.DictReader(open(ROOT / "data/v221_rerun/two_structures/values_v221.tsv"), delimiter="\t"))
        + list(csv.DictReader(open(ROOT / "data/v221_rerun/two_structures/homstrad_ctrl_values_v221.tsv"), delimiter="\t"))
    )

    by_set = defaultdict(dict)
    for r in v_rows:
        if r["scoring"] == "superposition":
            by_set[r["set"]][r["program"]] = r
        elif r["set"] == "Conformations" and r["program"] == "LoL-align native pairs":
            by_set[r["set"]][r["program"]] = r

    for setname, progs in sorted(by_set.items()):
        ic_row = progs["ICARUS"]
        ic_paths = [p for p in ic_row["source"].split(";") if p]
        ic_pairs = read_per_pair(ic_paths)

        if setname == "CP-seq":
            p2u = cp_pair_to_unit
            units = sorted(set(p2u.values()))
            ic_vec = aggregate_units(ic_pairs, p2u, units)
            unit_desc = "family"
        elif setname == "BAliBASE 8":
            p2u = b8_pair_to_unit
            units = sorted(set(p2u.values()))
            ic_vec = aggregate_units(ic_pairs, p2u, units)
            unit_desc = "family"
        elif setname == "Conformations":
            p2u = conf_pair_to_unit
            units = sorted(set(p2u.values()))
            ic_vec = aggregate_units(ic_pairs, p2u, units)
            unit_desc = "protein"
        else:
            units = sorted(ic_pairs.keys())
            ic_vec = np.array([ic_pairs[u] for u in units], dtype=float)
            unit_desc = "family" if setname in ("HOMSTRAD", "HOMSTRAD-cp") else "pair"

        for pname, prow in sorted(progs.items()):
            if pname == "ICARUS":
                continue
            ppaths = [p for p in prow["source"].split(";") if p]
            col = "native_ref_agreement" if prow["scoring"] == "own pairs" else "ref_agreement"
            ppairs = read_per_pair(ppaths, col=col)
            if setname in ("CP-seq", "BAliBASE 8", "Conformations"):
                pvec = aggregate_units(ppairs, p2u, units)
            else:
                pvec = np.array([ppairs.get(u, 0.0) for u in units], dtype=float)

            disp_name = "TM-align -cp" if pname == "TM-align -cp superposition" else pname
            make_rec(
                records, "A_Pairwise_Fig2_SuppT1", f"Pairwise::{setname}", setname,
                "reference_pair_recovery_pct", unit_desc,
                "ICARUS2", disp_name, ic_vec, pvec, rng,
                note=f"n_pairs={prow['pairs']}, scoring={prow['scoring']}",
            )


def run_family_B(records, rng):
    set_dir = ROOT / "data" / "repeatsdb" / "set"
    scores_path = ROOT / "data" / "v221_rerun" / "repeatsdb" / "runs" / "2026-10-30_scores.tsv"
    members = {r["id"]: r for r in csv.DictReader(open(set_dir / "members.tsv"), delimiter="\t")}
    pairs = list(csv.DictReader(open(set_dir / "pairs.tsv"), delimiter="\t"))

    rnames = {
        "icarus2": "ICARUS2",
        "tmalign": "TM-align",
        "tmalign_cp": "TM-align -cp",
        "usalign": "US-align",
        "usalign_mm7": "US-align -mm 7",
        "usalign_ns": "US-align -mm 7",
        "kpax": "KPAX",
        "kpax_flex": "KPAX flexible",
        "fatcat_rigid": "FATCAT rigid",
        "fatcat_flex": "FATCAT flexible",
        "foldseek_3di": "Foldseek",
        "foldseek_tm": "Foldseek (TM-align mode)",
        "foldseek_lol": "LoL-align",
        "lolalign": "LoL-align",
        "dali": "DALI",
        "reseek": "Reseek",
    }
    idx = {(p["id1"], p["id2"]): k for k, p in enumerate(pairs)}
    methods = sorted({r["method"] for r in csv.DictReader(open(scores_path), delimiter="\t")})
    X = {m: np.full(len(pairs), np.nan) for m in methods}
    for r in csv.DictReader(open(scores_path), delimiter="\t"):
        X[r["method"]][idx[(r["id1"], r["id2"])]] = float(r["units_in_order"]) * 100.0

    rng_s = np.random.default_rng(SEED)
    by_t = defaultdict(list)
    for mid, r in members.items():
        by_t[r["topology"]].append(mid)
    W = np.ones((N_BOOT, len(pairs)))
    for t, ids in sorted(by_t.items()):
        pos = {mid: i for i, mid in enumerate(ids)}
        ks = [k for k, p in enumerate(pairs) if p["topology"] == t]
        if not ks:
            continue
        counts = rng_s.multinomial(len(ids), [1.0 / len(ids)] * len(ids), size=N_BOOT)
        a_i = np.array([pos[pairs[k]["id1"]] for k in ks])
        b_i = np.array([pos[pairs[k]["id2"]] for k in ks])
        W[:, ks] = counts[:, a_i] * counts[:, b_i]

    subsets = [
        ("RepeatsDB all pairs", lambda p: True),
        ("RepeatsDB same fold", lambda p: p["level"] == "same fold"),
        ("RepeatsDB cross-fold (same topology)", lambda p: p["level"] == "same topology"),
        ("RepeatsDB TIM barrels", lambda p: p["topology"] == "4.1"),
        ("RepeatsDB same fold non-TIM", lambda p: p["level"] == "same fold" and p["topology"] != "4.1"),
    ]
    for sname, sel in subsets:
        mask = np.array([sel(p) for p in pairs])
        w = W[:, mask]
        sw = w.sum(1)
        ok = sw > 0
        ic_vec = X["icarus2"][mask]
        ic_rep = (w[ok] @ ic_vec) / sw[ok]
        for m in methods:
            if m == "icarus2":
                continue
            m_vec = X[m][mask]
            m_rep = (w[ok] @ m_vec) / sw[ok]
            d_rep = ic_rep - m_rep
            lo_s, hi_s = np.percentile(d_rep, [2.5, 97.5])
            p_le = (np.sum(d_rep <= 0.0) + 1) / (len(d_rep) + 1)
            p_ge = (np.sum(d_rep >= 0.0) + 1) / (len(d_rep) + 1)
            p_struct = min(1.0, 2.0 * min(p_le, p_ge))

            make_rec(
                records, "B_RepeatsDB_SuppFig1_SuppT2", f"RepeatsDB::{sname}", sname,
                "units_in_order_pct", "pair (structure-clustered bootstrap)",
                "ICARUS2", rnames.get(m, m), ic_vec, m_vec, rng,
                note=f"struct_boot_CI=[{lo_s:.2f},{hi_s:.2f}], struct_boot_2sided_p={p_struct:.6g}",
            )
            records[-1]["cluster_boot_ci_low"] = float(lo_s)
            records[-1]["cluster_boot_ci_high"] = float(hi_s)
            records[-1]["cluster_boot_2sided_p"] = float(p_struct)
            records[-1]["n_clusters"] = len({pairs[k]["id1"] for k in np.flatnonzero(mask)} |
                                            {pairs[k]["id2"] for k in np.flatnonzero(mask)})


def run_family_C(records, rng, sp_npz_path: Path, lol_ret_path: Path, fs_inf_label: str, lol_has_hdr: bool):
    eval_dir = ROOT / "data" / "v221_bench" / "eval"
    prob_dir = ROOT / "data" / "evalue" / "probtest"

    def load_groups_h(set_name, rd, scope):
        z = np.load(prob_dir / f"labels_{set_name}.npz", allow_pickle=True)
        names = [str(x) for x in z["names"]]
        keys = json.loads(str(z["keys"]))
        group = np.array([k[0] if k else "none" for k in keys])
        T = z["TA"].copy() if rd == "main" else z["related"].copy()
        np.fill_diagonal(T, False)
        if scope == "all":
            q_rows = np.arange(len(names))
        else:
            pos = {q: k for k, q in enumerate(names)}
            q_rows = np.array([pos[x.strip()] for x in open(prob_dir / "subset_h2.txt") if x.strip()])
        has_rel = T[q_rows].sum(1) > 0
        return group[q_rows[has_rel]]

    specs_h = [
        ("h2", "PDB-test-5k", "main", "all", ["ICARUS", "ICARUS (default)", "ICARUS + tree"]),
        ("h2", "PDB-test-5k (other-fold beside)", "beside", "all", ["ICARUS", "ICARUS + tree"]),
        ("h2", "PDB-test-5k 300-query", "main", "300", ["ICARUS", "ICARUS (default)", "ICARUS + tree"]),
        ("h1_domains", "AF-dom-test-8k", "main", "all", ["ICARUS", "ICARUS (default)", "ICARUS + tree"]),
        ("h1_chains", "AF-test-2k", "main", "all", ["ICARUS", "ICARUS (default)", "ICARUS + tree"]),
    ]

    for sname, disp, rd, scope, bases in specs_h:
        npz = np.load(eval_dir / f"{sname}_perquery.npz")
        grp = load_groups_h(sname, rd, scope)
        prefix = f"{rd}|{scope}|"
        progs = sorted(k[len(prefix):] for k in npz.files if k.startswith(prefix))
        for base in bases:
            if base not in progs:
                continue
            a = np.asarray(npz[prefix + base], dtype=float)
            for other in progs:
                if other == base or other == "ICARUS (E-value)":
                    continue
                if other in bases and bases.index(other) > bases.index(base):
                    continue
                b = np.asarray(npz[prefix + other], dtype=float)
                make_rec(
                    records, "C_IndependentSearch_Fig3_SuppT5", f"IndepSearch::{disp}::{base}",
                    f"{disp} ({base})", "sensitivity_first_fp", "query (fold-group clustered)",
                    base, other, a, b, rng, groups=grp,
                )

    sp_npz = np.load(sp_npz_path)
    lab = np.load(ROOT / "data/evalue/next/partB/labels.npz", allow_pickle=True)
    qn = [str(x) for x in np.load(ROOT / "data/precluster/step2/leads/truth_B.npz")["names"]]
    qpos = {str(q): k for k, q in enumerate(lab["queries"])}
    rows_99 = [qpos[q] for q in qn]
    sp_grp = lab["group"][rows_99]

    for rd in ("other folds", "look-alikes"):
        sp_bases = ["ICARUS --fast", "ICARUS (default)", "ICARUS", "ICARUS (default) + tree", "ICARUS --exhaustive + tree"]
        sp_comps = ["LoL-align", "LoL-align (probability)", "Foldseek", "Reseek"]
        for base in sp_bases:
            a = np.asarray(sp_npz[f"{rd}|{base}"], dtype=float)
            for other in sp_comps:
                b = np.asarray(sp_npz[f"{rd}|{other}"], dtype=float)
                make_rec(
                    records, "C_IndependentSearch_Fig3_SuppT5", f"SwissProt546k::{rd}::{base}",
                    f"Swiss-Prot 546k ({rd}; {base})", "sensitivity_first_fp", "query (fold-group clustered)",
                    base, other, a, b, rng, groups=sp_grp,
                )
        for b1, b2 in [("ICARUS --exhaustive + tree", "ICARUS"),
                       ("ICARUS (default)", "ICARUS"),
                       ("ICARUS (default) + tree", "ICARUS (default)"),
                       ("ICARUS (default)", "ICARUS --fast")]:
            a = np.asarray(sp_npz[f"{rd}|{b1}"], dtype=float)
            b = np.asarray(sp_npz[f"{rd}|{b2}"], dtype=float)
            make_rec(
                records, "C_IndependentSearch_Fig3_SuppT5", f"SwissProt546k::{rd}::internal",
                f"Swiss-Prot 546k ({rd}; internal)", "sensitivity_first_fp", "query (fold-group clustered)",
                b1, b2, a, b, rng, groups=sp_grp,
            )

    qnames = list(lab["queries"])
    tnames = list(lab["targets"])
    q2i = {q: i for i, q in enumerate(qnames)}
    t2i = {t: i for i, t in enumerate(tnames)}
    TA = lab["TA"]

    def read_ret(path, is_gz=False, has_hdr=True):
        op = gzip.open if is_gz else open
        hits = defaultdict(set)
        seen_q = set()
        with op(path, "rt") as f:
            if has_hdr:
                next(f)
            for line in f:
                p = line.split("\t", 2)
                q, t = p[0], p[1]
                if q.lower() == "query" and t.lower() == "target":
                    continue
                if q.endswith((".pdb", ".cif")):
                    q = q[:-4]
                if t.endswith((".pdb", ".cif")):
                    t = t[:-4]
                if q == t:
                    continue
                seen_q.add(q)
                qi = q2i.get(q)
                ti = t2i.get(t)
                if qi is not None and ti is not None:
                    hits[qi].add(ti)
        return hits, seen_q

    sp_ic_dir = ROOT / "data/v221_bench/icarus/swissprot"
    sp_cp_dir = ROOT / "data/v221_bench/comp/swissprot"
    def_hits, def_q = read_ret(sp_ic_dir / "default.tsv", False, True)
    fast_hits, _ = read_ret(sp_ic_dir / "fast.tsv", False, True)
    fs_inf_hits, _ = read_ret(lol_ret_path, str(lol_ret_path).endswith(".gz"), lol_has_hdr)
    fs_def_hits, _ = read_ret(sp_cp_dir / "foldseek.m8.gz", True, False)

    q99 = sorted(q2i[q] for q in def_q if q in q2i)
    ret_grp = lab["group"][q99]
    ret_arrs = {}
    for nm, h in [("ICARUS (default)", def_hits), ("ICARUS --fast", fast_hits),
                  (fs_inf_label, fs_inf_hits), ("Foldseek (default)", fs_def_hits)]:
        ret_arrs[nm] = np.array([
            100.0 * len(h[qi] & set(np.flatnonzero(TA[qi]))) / int(TA[qi].sum())
            for qi in q99
        ], dtype=float)

    for ic_m in ("ICARUS (default)", "ICARUS --fast"):
        for fs_m in (fs_inf_label, "Foldseek (default)"):
            make_rec(
                records, "C_IndependentSearch_Fig3_SuppT5", "SwissProt546k::prefilter_retention",
                "Swiss-Prot 546k prefilter retention (ED Fig. 8a)", "homolog_retention_pct",
                "query (fold-group clustered)", ic_m, fs_m, ret_arrs[ic_m], ret_arrs[fs_m], rng, groups=ret_grp,
            )


def run_family_D(records, rng):
    val_dir = ROOT / "report" / "values"

    def proc_unweighted(fn, bench_disp, levels, bases):
        d = json.load(open(val_dir / fn))
        for lev in levels:
            for base in bases:
                if base not in d or lev not in d[base]:
                    continue
                a = np.asarray(d[base][lev]["per_query"], dtype=float)
                for other in sorted(d.keys()):
                    if other == base or other == "ICARUS (E-value)" or lev not in d[other]:
                        continue
                    if other in bases and bases.index(other) > bases.index(base):
                        continue
                    b = np.asarray(d[other][lev]["per_query"], dtype=float)
                    make_rec(
                        records, "D_ReusedSearch_Fig3_SuppT4", f"{bench_disp}::{lev}::{base}",
                        f"{bench_disp} {lev} ({base})", "sensitivity_first_fp", "query",
                        base, other, a, b, rng,
                    )

    def proc_weighted(fn, bench_disp, levels, bases):
        d = json.load(open(val_dir / fn))
        for lev in levels:
            for base in bases:
                if base not in d or lev not in d[base]:
                    continue
                pq_a = np.asarray(d[base][lev]["per_query"], dtype=float)
                grps = np.asarray(d[base][lev]["groups"])
                ug, inv = np.unique(grps, return_inverse=True)
                G = len(ug)
                ga = np.zeros(G); cnt = np.zeros(G)
                np.add.at(ga, inv, pq_a); np.add.at(cnt, inv, 1.0)
                ga /= cnt
                for other in sorted(d.keys()):
                    if other == base or other == "ICARUS (E-value)" or lev not in d[other]:
                        continue
                    if other in bases and bases.index(other) > bases.index(base):
                        continue
                    pq_b = np.asarray(d[other][lev]["per_query"], dtype=float)
                    gb = np.zeros(G)
                    np.add.at(gb, inv, pq_b)
                    gb /= cnt
                    make_rec(
                        records, "D_ReusedSearch_Fig3_SuppT4", f"{bench_disp}::{lev}::{base}",
                        f"{bench_disp} {lev} ({base})", "group_weighted_sensitivity_first_fp",
                        f"SCOP group (G={G}, equal-group weighted)",
                        base, other, ga, gb, rng,
                    )

    proc_unweighted("search_scope40.json", "SCOPe40 (metafold)", ["family", "superfamily", "fold", "metafold"],
                    ["ICARUS", "ICARUS + tree"])
    proc_unweighted("search_scope40_foldrule.json", "SCOPe40 (strict per-fold)", ["family", "superfamily", "fold"],
                    ["ICARUS", "ICARUS + tree"])
    proc_weighted("search_scope40_weighted.json", "SCOPe40 (group-weighted metafold)",
                  ["family", "superfamily", "fold", "metafold"], ["ICARUS", "ICARUS + tree"])
    proc_unweighted("search_scop40_sample.json", "SCOP40 250q (metafold)", ["family", "superfamily", "fold"],
                    ["ICARUS", "ICARUS (every pair of the database)", "ICARUS + tree"])
    proc_weighted("search_scop40_sample_weighted.json", "SCOP40 250q (group-weighted metafold)",
                  ["family", "superfamily", "fold"], ["ICARUS", "ICARUS + tree"])
    proc_unweighted("search_partA.json", "PDB-2025", ["headline", "clean"], ["ICARUS", "ICARUS + tree"])
    proc_unweighted("search_partA300.json", "PDB-2025 300q", ["headline", "clean"], ["ICARUS", "ICARUS + tree"])
    proc_unweighted("search_partB.json", "AF 200q reranking", ["other folds", "look-alikes"], ["ICARUS"])


def run_family_E(records, rng):
    lo_ev = ROOT / "data" / "v221_bench" / "leaveout_tree" / "eval"
    prob_dir = ROOT / "data" / "evalue" / "probtest"
    lookup = ROOT / "data" / "lolalign" / "analysis_repo" / "scop_lookup.fix.tsv"
    scop_fold = {l.split()[0]: ".".join(l.split()[1].split(".")[:2]) for l in open(lookup)}

    for sname, disp in [("h2", "PDB-test-5k leave-out"),
                        ("h1_domains", "AF-dom-test-8k leave-out"),
                        ("h1_chains", "AF-test-2k leave-out")]:
        js = json.load(open(lo_ev / f"{sname}.json"))
        npz = np.load(lo_ev / f"{sname}_perquery.npz")
        z = np.load(prob_dir / f"labels_{sname}.npz", allow_pickle=True)
        n2g = {str(nm): (k[0] if k else "none") for nm, k in zip(z["names"], json.loads(str(z["keys"])))}
        grp = np.array([n2g[q] for q in js["counted_names"]])

        lo_arr = np.asarray(npz["default + tree, query outside the tree"], dtype=float)
        for comp in ("ICARUS default", "LoL-align", "default + tree, query in the tree"):
            b = np.asarray(npz[comp], dtype=float)
            make_rec(
                records, "E_LeaveOutTree_SuppT11", f"LeaveOut::{disp}", disp,
                "sensitivity_first_fp", "held-out query (fold-group clustered)",
                "ICARUS2 (sensitive, left-out)", comp, lo_arr, b, rng, groups=grp,
            )

    s40_npz = np.load(lo_ev / "scope40_perquery.npz")
    look = SL.scop()
    held_s40 = SL.names_of(ROOT / "data/v221_bench/leaveout_tree/scope40/heldout.names")
    red_s40 = [SL.base(p) for p in SL.names_of(ROOT / "data/v221_bench/leaveout_tree/scope40/reduced.list")]

    for rule, levels in [("metafold rule", [(0, "family"), (1, "superfamily"), (2, "fold"), (3, "metafold")]),
                         ("strict fold rule", [(2, "fold")])]:
        mf = SL.metamap(rule == "strict fold rule")
        den = SL.scope_denoms(held_s40, red_s40, look, mf)
        counted = [q for q in held_s40 if den[q][0] > 0 and den[q][1] > 0 and den[q][2] > 0]
        lo_mat = np.asarray(s40_npz[f"{rule}|default + tree, query outside the tree"], dtype=float)
        for col_i, lev in levels:
            a_col = lo_mat[:, col_i]
            valid = np.isfinite(a_col)
            grp = np.array([scop_fold[q] for q in counted])[valid]
            a = a_col[valid]
            for comp in ("ICARUS default", "LoL-align", "default + tree, query in the tree"):
                b = np.asarray(s40_npz[f"{rule}|{comp}"], dtype=float)[valid, col_i]
                make_rec(
                    records, "E_LeaveOutTree_SuppT11", f"LeaveOut::SCOPe40::{rule}::{lev}",
                    f"SCOPe40 leave-out ({rule}, {lev})", "sensitivity_first_fp",
                    "held-out query (SCOP fold clustered)",
                    "ICARUS2 (sensitive, left-out)", comp, a, b, rng, groups=grp,
                )


def run_family_F(records, rng):
    t1 = ROOT / "data" / "paper_2100" / "speed" / "task1"
    d_dir = t1 / "eval" / "scope40_meta"
    qids = [line.strip() for line in open(t1 / "queries.ids") if line.strip()]
    dfs = {k: pd.read_csv(d_dir / f"{k}.rocx", sep="\t").set_index("NAME").loc[qids] for k in ("single_1", "two_1", "light_1")}
    idx = dfs["single_1"].index
    for lev, col in [("family", "FAM"), ("superfamily", "SFAM"), ("fold", "FOLD"), ("metafold", "META")]:
        ref = pd.to_numeric(dfs["single_1"].loc[idx, col], errors="coerce")
        ok = ref.notna()
        b = ref[ok].to_numpy(float)
        for cand, cname in [("two_1", "ICARUS2 (two-pass)"), ("light_1", "ICARUS2 (light pass only)")]:
            a = pd.to_numeric(dfs[cand].loc[idx, col], errors="coerce")[ok].to_numpy(float)
            make_rec(
                records, "F_TwoPass_SuppFig3", f"TwoPass_SCOPe40_200q::{lev}",
                f"SCOPe40 200q two-pass ({lev})", "sensitivity_first_fp", "query",
                cname, "ICARUS2 (--single-pass)", a, b, rng,
            )


def run_family_G(records, rng):
    new_dir = ROOT / "data" / "v221_rerun" / "msa" / "test"
    base_dir = ROOT / "data" / "msta" / "final" / "test" / "moved"
    sets = [("homstrad", "HOMSTRAD test"), ("malidup", "MALIDUP test"),
            ("malisam", "MALISAM test"), ("sisy", "SISYPHUS")]
    tools = [
        ("ICARUS2", lambda k: new_dir / f"{k}.final.v221.tsv"),
        ("ICARUS2 (star)", lambda k: new_dir / f"{k}.final.star221.tsv"),
        ("FoldMason refined", lambda k: base_dir / k / "final.foldmason_refine.tsv"),
        ("FoldMason", lambda k: base_dir / k / "final.foldmason.tsv"),
        ("US-align -mm 4", lambda k: base_dir / k / "final.usalign.tsv"),
        ("mTM-align", lambda k: base_dir / k / "final.mtmalign.tsv"),
    ]

    def read_msa_tsv(path):
        out = {}
        for r in csv.DictReader(open(path), delimiter="\t"):
            ok = r["status"] == "ok"
            sp = float(r["sp"]) if (ok and r["sp"] not in ("", "NA")) else 0.0
            ld = 100.0 * float(r["msa_lddt"]) if (ok and r["msa_lddt"] not in ("", "NA")) else 0.0
            out[r["family"]] = (sp, ld)
        return out

    for key, disp in sets:
        data = {nm: read_msa_tsv(fn(key)) for nm, fn in tools}
        fams = sorted(data["ICARUS2"].keys())
        ic_sp = np.array([data["ICARUS2"][f][0] for f in fams])
        ic_ld = np.array([data["ICARUS2"][f][1] for f in fams])
        for nm, _ in tools[1:]:
            o_sp = np.array([data[nm][f][0] for f in fams])
            o_ld = np.array([data[nm][f][1] for f in fams])
            make_rec(records, "G_MSA_Fig5_SuppT7", f"MSA_SP::{disp}", f"{disp} (SP)", "sum_of_pairs_pct", "family",
                     "ICARUS2", nm, ic_sp, o_sp, rng)
            make_rec(records, "G_MSA_Fig5_SuppT7", f"MSA_LDDT::{disp}", f"{disp} (MSA-LDDT)", "msa_lddt_x100", "family",
                     "ICARUS2", nm, ic_ld, o_ld, rng)

    # Capability MSA sets (self-contained reader matching benchmark/capabilities)
    c_dir = ROOT / "data" / "capabilities"
    v_dir = ROOT / "data" / "v221_rerun" / "msa" / "cap"
    m_dir = ROOT / "data" / "lolalign" / "pairwise" / "msa"
    label_map = {"icarus_star": "ICARUS2 (star)", "icarus": "ICARUS2", "usalign": "US-align -mm 4",
                 "mtmalign": "mTM-align", "foldmason": "FoldMason", "foldmason_refine": "FoldMason refined"}

    def read_set_scores(*dirs):
        out = defaultdict(dict)
        for d in dirs:
            d = Path(d)
            if not d.is_dir():
                continue
            for p in sorted(d.glob("scores.*.tsv")):
                for r in csv.DictReader(open(p), delimiter="\t"):
                    prog = r.get("program") or p.stem.split(".", 1)[1]
                    st = r.get("set") or r.get("family") or r.get("case")
                    val_raw = r.get("ref_agreement") if "ref_agreement" in r else r.get("recovered")
                    v = 0.0 if val_raw in ("", "NA", "nan", None) else 100.0 * float(val_raw)
                    out[prog][st] = v
        return out

    def by_unit(scores_dict, unit_of):
        g = defaultdict(list)
        for k, u in unit_of.items():
            g[u].append(scores_dict.get(k, 0.0))
        return {u: float(np.mean(vs)) for u, vs in g.items()}

    hom_dirs = [v_dir / "homstrad_cp/runs" / h / "cp" for h in ("dev", "test")] + [m_dir / "homstrad_cp" / h for h in ("dev", "test")]
    bal_dirs = [v_dir / "balibase8/runs/sets", m_dir / "balibase8"]
    conf_dirs = [v_dir / "conf_families/runs" / h / "sets" for h in ("dev", "test")] + [m_dir / "conf" / h for h in ("dev", "test")]

    # Determine kept Conformations MSA sets (control easy sets where control_scores keeps valid sets)
    if (ROOT / "benchmark" / "capabilities").is_dir():
        sys.path.insert(0, str(ROOT / "benchmark" / "capabilities"))
        import figures as cap_fg  # noqa: E402
        import tables as cap_tables  # noqa: E402
        easy = defaultdict(dict)
        for h in ("dev", "test"):
            for p, s in cap_tables.control_scores(c_dir / "conf_families/sets", v_dir / "conf_families/runs" / h / "sets").items():
                easy[p].update(s)
        csets = sorted(easy["icarus"])
        seed_map = {s: s.rsplit("_", 1)[0] for s in csets}
        for cname, rdirs, base_key, unit_desc in [
            ("MSA HOMSTRAD-cp", hom_dirs, "icarus_star", "family"),
            ("MSA BAliBASE 8", bal_dirs, "icarus_star", "family"),
            ("MSA Conformations", conf_dirs, "icarus", "protein"),
        ]:
            b = cap_fg.set_scores(*rdirs)
            if cname == "MSA Conformations":
                vals = {p: cap_fg.by_unit(s, seed_map) for p, s in b.items()}
                units = sorted(set(seed_map.values()))
            else:
                vals = b
                units = sorted(b["icarus"])
            a_vec = np.array([vals[base_key].get(u, 0.0) for u in units], dtype=float)
            for tkey, tlbl in label_map.items():
                if tkey == base_key:
                    continue
                b_vec = np.array([vals.get(tkey, {}).get(u, 0.0) for u in units], dtype=float)
                make_rec(records, "G_MSA_Fig5_SuppT7", f"MSA_Cap::{cname}", cname,
                         "reference_pair_recovery_pct", unit_desc, label_map[base_key], tlbl, a_vec, b_vec, rng)
    else:
        for cname, rdirs, base_key, unit_desc in [
            ("MSA HOMSTRAD-cp", hom_dirs, "icarus_star", "family"),
            ("MSA BAliBASE 8", bal_dirs, "icarus_star", "family"),
            ("MSA Conformations", conf_dirs, "icarus", "protein"),
        ]:
            b = read_set_scores(*rdirs)
            if cname == "MSA Conformations":
                seed_map = {s: s.rsplit("_", 1)[0] for s in b["icarus"] if not s.endswith("_ctrl")}
                vals = {p: by_unit(s, seed_map) for p, s in b.items()}
                units = sorted(set(seed_map.values()))
            else:
                vals = b
                units = sorted(b["icarus"])
            a_vec = np.array([vals[base_key].get(u, 0.0) for u in units], dtype=float)
            for tkey, tlbl in label_map.items():
                if tkey == base_key:
                    continue
                b_vec = np.array([vals.get(tkey, {}).get(u, 0.0) for u in units], dtype=float)
                make_rec(records, "G_MSA_Fig5_SuppT7", f"MSA_Cap::{cname}", cname,
                         "reference_pair_recovery_pct", unit_desc, label_map[base_key], tlbl, a_vec, b_vec, rng)


def run_family_H(records, rng):
    def read_mm(path):
        out = {}
        for r in csv.DictReader(open(path), delimiter="\t"):
            try:
                v = float(r["tm1_rc"])
            except (ValueError, KeyError):
                v = np.nan
            out[(r["code1"], r["code2"])] = (v, r)
        return out

    for sname, folder, common_n in [
        ("FS-MM benchmark (<=12 ch)", ROOT / "data/v221_rerun/complexes/bench", 765),
        ("Heteromers (<=12 ch)", ROOT / "data/v221_rerun/complexes/hetero", 216),
    ]:
        t = {k: read_mm(folder / f"{k}.tsv") for k in ("icarus", "usalign", "fsmmtm", "fsmm")}
        common = sorted(k for k in t["icarus"] if all(k in t[p] and np.isfinite(t[p][k][0]) for p in t))
        assert len(common) == common_n, (sname, len(common), common_n)
        ic_tm = np.array([t["icarus"][k][0] for k in common])
        ic_bin = ic_tm >= 0.65
        for comp, clbl in [("usalign", "US-align"), ("fsmmtm", "Foldseek-Multimer (TM)"), ("fsmm", "Foldseek-Multimer (default)")]:
            o_tm = np.array([t[comp][k][0] for k in common])
            o_bin = o_tm >= 0.65
            make_rec(
                records, "H_Multimer_Fig6", f"Multimer::{sname}::TM>=0.65", f"{sname} (TM>=0.65)",
                "pct_pairs_tm_ge_0.65", "complex pair",
                "ICARUS2", clbl, ic_bin.astype(float) * 100.0, o_bin.astype(float) * 100.0, rng,
                binary_a=ic_bin, binary_b=o_bin,
            )
            make_rec(
                records, "H_Multimer_Fig6", f"Multimer::{sname}::continuous_TM", f"{sname} (continuous TM)",
                "complex_tm_score", "complex pair",
                "ICARUS2", clbl, ic_tm, o_tm, rng,
            )

        all_keys = sorted(k for k in t["icarus"] if all(k in t[p] and np.isfinite(t[p][k][0]) for p in ("icarus", "fsmmtm", "fsmm")))
        ic_tm_all = np.array([t["icarus"][k][0] for k in all_keys])
        ic_bin_all = ic_tm_all >= 0.65
        for comp, clbl in [("fsmmtm", "Foldseek-Multimer (TM)"), ("fsmm", "Foldseek-Multimer (default)")]:
            o_tm_all = np.array([t[comp][k][0] for k in all_keys])
            o_bin_all = o_tm_all >= 0.65
            make_rec(
                records, "H_Multimer_Fig6", f"Multimer::{sname.split(' ')[0]}_all{len(all_keys)}::TM>=0.65",
                f"{sname.split(' ')[0]} all {len(all_keys)} pairs (TM>=0.65)",
                "pct_pairs_tm_ge_0.65", "complex pair",
                "ICARUS2", clbl, ic_bin_all.astype(float) * 100.0, o_bin_all.astype(float) * 100.0, rng,
                binary_a=ic_bin_all, binary_b=o_bin_all,
            )

    m_moves = ROOT / "data/v221_timing/M/out/pairs_moves"
    mv = {k: {(r["code1"], r["code2"]): r for r in csv.DictReader(open(m_moves / f"{k}.tsv"), delimiter="\t")}
          for k in ("icarus", "usalign", "fsmmtm", "fsmm")}
    keys29 = sorted(mv["icarus"].keys())
    ic_rig, ic_flx, us_v, ft_v, fs_v = [], [], [], [], []
    for k in keys29:
        ri = mv["icarus"][k]
        scol = "tm1_rc" if abs(float(ri["tm1_rc"]) - float(ri["tm_rigid"])) <= abs(float(ri["tm2_rc"]) - float(ri["tm_rigid"])) else "tm2_rc"
        ic_rig.append(float(ri[scol]))
        ic_flx.append(float(ri["tm_flex"]))
        us_v.append(float(mv["usalign"][k][scol]))
        ft_v.append(float(mv["fsmmtm"][k][scol]))
        fs_v.append(float(mv["fsmm"][k][scol]))
    ic_rig, ic_flx, us_v, ft_v, fs_v = map(np.array, (ic_rig, ic_flx, us_v, ft_v, fs_v))
    best_r = np.maximum.reduce([ic_rig, us_v, ft_v, fs_v])
    for clbl, arr in [("US-align", us_v), ("Foldseek-Multimer (TM)", ft_v), ("Foldseek-Multimer (default)", fs_v)]:
        make_rec(records, "H_Multimer_Fig6", "Multimer::TwoState29::within0.02", "Two-state 29 (rigid within 0.02)",
                 "pct_within_0.02_best_rigid", "complex pair",
                 "ICARUS2 (rigid)", clbl, ((best_r - ic_rig) <= 0.02).astype(float) * 100.0,
                 ((best_r - arr) <= 0.02).astype(float) * 100.0, rng,
                 binary_a=(best_r - ic_rig) <= 0.02, binary_b=(best_r - arr) <= 0.02)
        make_rec(records, "H_Multimer_Fig6", "Multimer::TwoState29::multi_group_TM", "Two-state 29 (multi-group TM)",
                 "complex_tm_score", "complex pair",
                 "ICARUS2 (multi-group)", clbl, ic_flx, arr, rng)


# =============================================================================
# Families I & J: Symmetric within-method tree lifts & symmetric tree-vs-tree
# =============================================================================
def is_tree_label(s: str) -> bool:
    s = str(s).lower()
    return any(k in s for k in ("tree", "left-out", "sensitive"))


def is_icarus_label(s: str) -> bool:
    s = str(s).lower()
    return ("icarus" in s) or ("default + tree" in s)


def group_aggregate(pq: np.ndarray, groups: np.ndarray):
    ug, inv = np.unique(groups, return_inverse=True)
    G = len(ug)
    sums = np.zeros(G, dtype=np.float64)
    cnts = np.zeros(G, dtype=np.float64)
    np.add.at(sums, inv, pq)
    np.add.at(cnts, inv, 1.0)
    return sums / cnts, G


def locate_tree_stats_dir() -> Path:
    env_d = os.environ.get("ICARUS_TREE_STATS_DIR")
    for cand in (
        ([Path(env_d)] if env_d else [])
        + [
            ROOT / "research" / "tree_generality" / "stats_final",
            ROOT / "data" / "v221_bench" / "tree_generality" / "stats_final",
            OUT_DIR / "tree_perquery",
        ]
    ):
        if (cand / "perquery_h2.npz").is_file():
            return cand
    raise FileNotFoundError(
        "Symmetric tree per-query NPZs (perquery_h2.npz, etc.) not found; run paper/benchmarks/tree_generality/ first."
    )


def load_scope40_merged(stats_dir: Path):
    merged = {}
    for sl in ("icarus", "tmalign", "lolalign", "dali_reseek", "foldseek"):
        p = stats_dir / f"pq_scope40_{sl}.npz"
        z = np.load(p, allow_pickle=True)
        for k in z.files:
            if k not in merged:
                merged[k] = z[k]
    return merged


def run_families_I_and_J(stats_dir: Path):
    h2 = np.load(stats_dir / "perquery_h2.npz", allow_pickle=True)
    h1d = np.load(stats_dir / "perquery_h1_domains.npz", allow_pickle=True)
    h1c = np.load(stats_dir / "perquery_h1_chains.npz", allow_pickle=True)
    pA = np.load(stats_dir / "perquery_partA.npz", allow_pickle=True)
    sp = np.load(stats_dir / "perquery_swissprot.npz", allow_pickle=True)
    s40 = load_scope40_merged(stats_dir)

    recs = []
    rng = np.random.default_rng(SEED)
    tf_lift = "I_SymmetricTreeLift_Fig3d_SuppFig8"
    tf_h2h = "J_SymmetricTreeH2H_Fig3d_SuppFig8"

    h_datasets = [
        ("PDB-test-5k", h2, [
            ("ICARUS2 (exhaustive)", "ICARUS2 (exhaustive) [official .ict]", "official db.ict/reduced.ict"),
            ("ICARUS2 (default)", "ICARUS2 (default) [official .ict]", "official db.ict/reduced.ict"),
            ("LoL-align (lolscore, 2-stage fam=0.65)", "LoL-align (lolscore) [2-stage fam=0.65]", "best in-tree 2-stage"),
            ("LoL-align (lolscore, 2-stage fam=0.55)", "LoL-align (lolscore) [2-stage fam=0.55]", "best leave-out 2-stage"),
            ("LoL-align (lolscore, 1-stage)", "LoL-align (lolscore) [1-stage]", "1-stage own tree"),
            ("LoL-align (logit prob, 2-stage)", "LoL-align (logit prob) [2-stage fam=8]", "2-stage fam=8 own tree"),
            ("Foldseek exh (bits, 2-stage)", "Foldseek exh (bits) [2-stage fam=250]", "2-stage fam=250 own tree"),
            ("Foldseek exh (bits, 1-stage)", "Foldseek exh (bits) [1-stage]", "1-stage own tree"),
            ("Foldseek exh (-log10 E)", "Foldseek exh (-log10 E) [1-stage]", "1-stage own tree"),
            ("Foldseek def (bits)", "Foldseek def (bits) [1-stage miss=0.0]", "1-stage miss=0.0 own tree"),
            ("Foldseek def (-log10 E)", "Foldseek def (-log10 E) [1-stage miss=-1.0]", "1-stage miss=-1.0 own tree"),
            ("Reseek (-log10 P)", "Reseek (-log10 P) [1-stage miss=0.0]", "1-stage miss=0.0 own tree"),
        ], ["ICARUS2 (exhaustive)", "ICARUS2 (default)"]),
        ("AF-dom-test-8k", h1d, [
            ("ICARUS2 (exhaustive)", "ICARUS2 (exhaustive) [official .ict]", "official db.ict/reduced.ict"),
            ("ICARUS2 (exhaustive, 1-stage)", "ICARUS2 (exhaustive) [1-stage]", "1-stage own tree"),
            ("ICARUS2 (default)", "ICARUS2 (default) [official .ict]", "official db.ict/reduced.ict"),
            ("LoL-align (lolscore)", "LoL-align (lolscore) [1-stage]", "1-stage own tree"),
            ("LoL-align (logit prob)", "LoL-align (logit prob) [1-stage]", "1-stage own tree"),
            ("Foldseek exh (bits)", "Foldseek exh (bits) [1-stage]", "1-stage own tree"),
            ("Foldseek exh (-log10 E)", "Foldseek exh (-log10 E) [1-stage]", "1-stage own tree"),
            ("Foldseek def (bits)", "Foldseek def (bits) [1-stage miss=0.0]", "1-stage miss=0.0 own tree"),
            ("Foldseek def (-log10 E)", "Foldseek def (-log10 E) [1-stage miss=-1.0]", "1-stage miss=-1.0 own tree"),
            ("Reseek (-log10 P)", "Reseek (-log10 P) [1-stage miss=0.0]", "1-stage miss=0.0 own tree"),
        ], ["ICARUS2 (exhaustive)", "ICARUS2 (default)"]),
        ("AF-test-2k", h1c, [
            ("ICARUS2 (exhaustive)", "ICARUS2 (exhaustive) [official .ict]", "official db.ict/reduced.ict"),
            ("ICARUS2 (exhaustive, 1-stage)", "ICARUS2 (exhaustive) [1-stage]", "1-stage own tree"),
            ("ICARUS2 (default)", "ICARUS2 (default) [official .ict]", "official db.ict/reduced.ict"),
            ("LoL-align (lolscore)", "LoL-align (lolscore) [1-stage]", "1-stage own tree"),
            ("LoL-align (logit prob)", "LoL-align (logit prob) [1-stage]", "1-stage own tree"),
            ("Foldseek exh (bits)", "Foldseek exh (bits) [1-stage]", "1-stage own tree"),
            ("Foldseek exh (-log10 E)", "Foldseek exh (-log10 E) [1-stage]", "1-stage own tree"),
            ("Foldseek def (bits)", "Foldseek def (bits) [1-stage miss=0.0]", "1-stage miss=0.0 own tree"),
            ("Foldseek def (-log10 E)", "Foldseek def (-log10 E) [1-stage miss=-1.0]", "1-stage miss=-1.0 own tree"),
            ("Reseek (-log10 P)", "Reseek (-log10 P) [1-stage miss=0.0]", "1-stage miss=0.0 own tree"),
        ], ["ICARUS2 (exhaustive)", "ICARUS2 (default)", "ICARUS2 (exhaustive, 1-stage)"]),
    ]

    for disp, npz, arms, ic_bases in h_datasets:
        arm_map = {lbl: k for lbl, k, _ in arms}
        note_map = {lbl: nt for lbl, _, nt in arms}
        comps = [lbl for lbl, _, _ in arms if not lbl.startswith("ICARUS2")]
        regimes = [("in-tree", "main", "groups_main", "query (fold-group clustered)"),
                   ("leave-out", "lo", "groups_lo", "held-out query (fold-group clustered)")]
        if disp == "PDB-test-5k":
            regimes.insert(1, ("in-tree beside R1", "bes", "groups_bes", "query (fold-group clustered)"))

        for r_disp, r_key, g_key, u_desc in regimes:
            grp = npz[g_key]
            for lbl, k, nt in arms:
                a = npz[f"tree_{r_key}|{k}"]
                b = npz[f"base_{r_key}|{k}"]
                make_rec(
                    recs, tf_lift, f"TreeLift::{disp}::{r_disp}", f"{disp} ({r_disp})",
                    "sensitivity_first_fp", u_desc,
                    f"{lbl} + own tree", f"{lbl} (pairwise)", a, b, rng, groups=grp, note=nt,
                )
            for ic_lbl in ic_bases:
                if ic_lbl == "ICARUS2 (exhaustive, 1-stage)" and r_key != "lo":
                    continue
                a = npz[f"tree_{r_key}|{arm_map[ic_lbl]}"]
                for clbl in comps:
                    b = npz[f"tree_{r_key}|{arm_map[clbl]}"]
                    make_rec(
                        recs, tf_h2h, f"SymTreeH2H::{disp}::{r_disp}::{ic_lbl}",
                        f"{disp} ({r_disp}; {ic_lbl})", "sensitivity_first_fp", u_desc,
                        f"{ic_lbl} + own tree", f"{clbl} + own tree", a, b, rng, groups=grp,
                        note=f"{note_map[ic_lbl]} vs {note_map[clbl]}",
                    )

    partA_arms = [
        ("ICARUS2", "ICARUS2 [official db.ict]", "v2.21.0 official db.ict (full) / 2-stage fam=8 (LO)"),
        ("KPAX (G-score)", "KPAX (G-score) [1-stage miss=0.0]", "1-stage miss=0.0 own tree"),
        ("LoL-align (lolscore)", "LoL-align (lolscore) [1-stage]", "1-stage own tree"),
        ("LoL-align (logit prob)", "LoL-align (logit prob) [1-stage]", "1-stage own tree"),
        ("DALI (Z-score)", "DALI (Z-score) [1-stage miss=0.0]", "1-stage miss=0.0 own tree"),
        ("Foldseek exh (bits)", "Foldseek exh (bits) [1-stage]", "1-stage own tree"),
        ("Foldseek exh (-log10 E)", "Foldseek exh (-log10 E) [1-stage]", "1-stage own tree"),
        ("TM-align (min TM)", "TM-align (min TM) [1-stage]", "1-stage own tree"),
        ("Foldseek def (bits)", "Foldseek def (bits) [1-stage miss=0.0]", "1-stage miss=0.0 own tree"),
        ("Foldseek def (-log10 E)", "Foldseek def (-log10 E) [1-stage miss=-1.0]", "1-stage miss=-1.0 own tree"),
        ("Reseek (-log10 P)", "Reseek (-log10 P) [1-stage miss=0.0]", "1-stage miss=0.0 own tree"),
        ("US-align -mm 7 (min TM)", "US-align -mm 7 (min TM) [1-stage]", "1-stage mirrored own tree"),
    ]
    for r_disp, r_key, g_key, u_desc in [
        ("ECOD X, in-tree", "head", "groups_head", "query (ECOD X-group clustered)"),
        ("Agreed, in-tree", "agr", "groups_agr", "query (ECOD X-group clustered)"),
        ("ECOD X, leave-out", "lo_head", "groups_lo_head", "held-out query (ECOD X-group clustered)"),
        ("Agreed, leave-out", "lo_agr", "groups_lo_agr", "held-out query (ECOD X-group clustered)"),
    ]:
        grp = pA[g_key]
        for lbl, k, nt in partA_arms:
            a = pA[f"tree_{r_key}|{k}"]
            b = pA[f"base_{r_key}|{k}"]
            make_rec(
                recs, tf_lift, f"TreeLift::PDB-2025::{r_disp}", f"PDB-2025 ({r_disp})",
                "sensitivity_first_fp", u_desc,
                f"{lbl} + own tree", f"{lbl} (pairwise)", a, b, rng, groups=grp, note=nt,
            )
        ic_a = pA[f"tree_{r_key}|ICARUS2 [official db.ict]"]
        for lbl, k, nt in partA_arms[1:]:
            cb = pA[f"tree_{r_key}|{k}"]
            make_rec(
                recs, tf_h2h, f"SymTreeH2H::PDB-2025::{r_disp}", f"PDB-2025 ({r_disp})",
                "sensitivity_first_fp", u_desc,
                "ICARUS2 + own tree", f"{lbl} + own tree", ic_a, cb, rng, groups=grp, note=nt,
            )

    s40_arms = [
        ("ICARUS2 (exhaustive)", "ICARUS2 exh [pairwise]", "ICARUS2 exh [official tree]", "official db.ict/reduced.ict"),
        ("ICARUS2 (default)", "ICARUS2 def [pairwise]", "ICARUS2 def [official tree]", "official db.ict/reduced.ict"),
        ("TM-align (TM-score)", "TM-align (TM-score) [pairwise]", "TM-align (TM-score) [1-stage]", "11k-node 1-stage own tree"),
        ("LoL-align (lolscore, 2-stage)", "LoL-align (lolscore) [pairwise]", "LoL-align (lolscore) [2-stage fam=0.55]", "11k-node 2-stage fam=0.55 own tree"),
        ("LoL-align (logit prob, 1-stage)", "LoL-align (logit prob) [pairwise]", "LoL-align (logit prob) [1-stage]", "11k-node 1-stage own tree"),
        ("LoL-align (logit prob, 2-stage)", "LoL-align (logit prob) [pairwise]", "LoL-align (logit prob) [2-stage fam=8.0]", "11k-node 2-stage fam=8 own tree"),
        ("DALI (Z-score)", "DALI (Z-score) [pairwise]", "DALI (Z-score) [1-stage miss=0.0]", "11,137-node 1-stage own tree"),
        ("Foldseek exh (bits)", "Foldseek exh (bits) [pairwise]", "Foldseek exh (bits) [1-stage miss=0.0]", "11k-node 1-stage miss=0 own tree"),
        ("Foldseek exh (-log10 E)", "Foldseek exh (-log10 E) [pairwise]", "Foldseek exh (-log10 E) [1-stage]", "11k-node 1-stage own tree"),
        ("Foldseek def (bits)", "Foldseek def (bits) [pairwise]", "Foldseek def (bits) [1-stage miss=0.0]", "11k-node 1-stage miss=0 own tree"),
        ("Foldseek def (-log10 E)", "Foldseek def (-log10 E) [pairwise]", "Foldseek def (-log10 E) [1-stage miss=-1.0]", "11k-node 1-stage miss=-1 own tree"),
        ("Reseek 3.01 (-log10 P)", "Reseek 3.01 (-log10 P) [pairwise]", "Reseek 3.01 (-log10 P) [1-stage min_obs]", "3.5k-graph 1-stage own tree"),
    ]
    s40_comps = s40_arms[2:]

    for reg_disp, reg_base, reg_tree, u_prefix in [
        ("in-tree 3566q", "full_3566", "full_placed", "query"),
        ("leave-out 689q", "leaveout_689", "leaveout_689", "held-out query"),
    ]:
        for rule_disp, rule_key, levels in [
            ("metafold", "meta", [(0, "family", "grp_fam"), (1, "superfamily", "grp_sfam"), (2, "fold", "grp_fold"), (3, "metafold", "grp_meta")]),
            ("strict", "strict", [(0, "family", "grp_fam"), (1, "superfamily", "grp_sfam"), (2, "fold", "grp_fold")]),
        ]:
            meta_pfx = f"meta|{reg_base}|{rule_key}"
            fold_grp_all = s40[f"{meta_pfx}|grp_fold"]
            for col_i, lev, wgrp_key in levels:
                wgrp_all = s40[f"{meta_pfx}|{wgrp_key}"]
                ref_pq = s40[f"{reg_tree}|{rule_key}|ICARUS2 exh [official tree]|pq"][:, col_i]
                valid = np.isfinite(ref_pq)
                grp_cluster = fold_grp_all[valid]
                wgrp = wgrp_all[valid]

                for lbl, kb, kt, nt in s40_arms:
                    a = s40[f"{reg_tree}|{rule_key}|{kt}|pq"][valid, col_i]
                    b = s40[f"{reg_base}|{rule_key}|{kb}|pq"][valid, col_i]
                    make_rec(
                        recs, tf_lift, f"TreeLift::SCOPe40::{reg_disp}::{rule_disp}::{lev}",
                        f"SCOPe40 {reg_disp} ({rule_disp}, {lev})", "sensitivity_first_fp",
                        f"{u_prefix} (SCOP fold clustered)",
                        f"{lbl} + own tree", f"{lbl} (pairwise)", a, b, rng, groups=grp_cluster, note=nt,
                    )

                ic_bases_s40 = [("ICARUS2 (exhaustive)", "ICARUS2 exh [official tree]")]
                if reg_tree == "leaveout_689":
                    ic_bases_s40.append(("ICARUS2 (default)", "ICARUS2 def [official tree]"))

                for ic_lbl, ic_kt in ic_bases_s40:
                    a = s40[f"{reg_tree}|{rule_key}|{ic_kt}|pq"][valid, col_i]
                    for clbl, _, ckt, cnt in s40_comps:
                        b = s40[f"{reg_tree}|{rule_key}|{ckt}|pq"][valid, col_i]
                        make_rec(
                            recs, tf_h2h, f"SymTreeH2H::SCOPe40::{reg_disp}::{rule_disp}::{lev}::{ic_lbl}",
                            f"SCOPe40 {reg_disp} ({rule_disp}, {lev}; {ic_lbl})", "sensitivity_first_fp",
                            f"{u_prefix} (SCOP fold clustered)",
                            f"{ic_lbl} + own tree", f"{clbl} + own tree", a, b, rng, groups=grp_cluster, note=cnt,
                        )

                if rule_disp == "metafold" or lev == "fold":
                    for lbl, kb, kt, nt in s40_arms:
                        ga, G = group_aggregate(s40[f"{reg_tree}|{rule_key}|{kt}|pq"][valid, col_i], wgrp)
                        gb, _ = group_aggregate(s40[f"{reg_base}|{rule_key}|{kb}|pq"][valid, col_i], wgrp)
                        make_rec(
                            recs, tf_lift, f"TreeLift::SCOPe40_weighted::{reg_disp}::{rule_disp}::{lev}",
                            f"SCOPe40 group-weighted {reg_disp} ({rule_disp}, {lev})",
                            "group_weighted_sensitivity_first_fp",
                            f"SCOP group (G={G}, equal-group weighted)",
                            f"{lbl} + own tree", f"{lbl} (pairwise)", ga, gb, rng, note=nt,
                        )
                    for ic_lbl, ic_kt in ic_bases_s40:
                        ga, G = group_aggregate(s40[f"{reg_tree}|{rule_key}|{ic_kt}|pq"][valid, col_i], wgrp)
                        for clbl, _, ckt, cnt in s40_comps:
                            gb, _ = group_aggregate(s40[f"{reg_tree}|{rule_key}|{ckt}|pq"][valid, col_i], wgrp)
                            make_rec(
                                recs, tf_h2h, f"SymTreeH2H::SCOPe40_weighted::{reg_disp}::{rule_disp}::{lev}::{ic_lbl}",
                                f"SCOPe40 group-weighted {reg_disp} ({rule_disp}, {lev}; {ic_lbl})",
                                "group_weighted_sensitivity_first_fp",
                                f"SCOP group (G={G}, equal-group weighted)",
                                f"{ic_lbl} + own tree", f"{clbl} + own tree", ga, gb, rng, note=cnt,
                            )

    sp_grp = sp["groups"]
    sp_ic_arms = [
        ("ICARUS2 (exhaustive)", "ICARUS2 (exhaustive)"),
        ("ICARUS2 (default)", "ICARUS2 (default)"),
        ("ICARUS2 --fast", "ICARUS2 --fast"),
    ]
    # Support NPZ keys named either 'LoL-align 4k (lolscore)' or 'LoL-align (lolscore)'
    lol_sc_key = "LoL-align 4k (lolscore)" if "base_r1|LoL-align 4k (lolscore)" in sp.files else "LoL-align (lolscore)"
    lol_pr_key = "LoL-align 4k (logit prob)" if "base_r1|LoL-align 4k (logit prob)" in sp.files else "LoL-align (logit prob)"
    sp_comp_arms = [
        ("LoL-align (lolscore)", lol_sc_key),
        ("LoL-align (logit prob)", lol_pr_key),
        ("Foldseek (bits)", "Foldseek (bits)"),
        ("Foldseek (-log10 E)", "Foldseek (-log10 E)"),
        ("Reseek (-log10 P)", "Reseek (-log10 P)"),
    ]
    for rd_disp, rd_key in [("other folds", "r1"), ("look-alikes", "r2")]:
        for disp_lbl, npz_key in sp_ic_arms + sp_comp_arms:
            a = sp[f"tree_{rd_key}|{npz_key}"]
            b = sp[f"base_{rd_key}|{npz_key}"]
            sfx = "+ tree" if disp_lbl.startswith("ICARUS2") else "+ cross-tree (afdb.ict)"
            make_rec(
                recs, tf_lift, f"TreeLift::SwissProt546k::{rd_disp}", f"Swiss-Prot 546k ({rd_disp})",
                "sensitivity_first_fp", "query (fold-group clustered)",
                f"{disp_lbl} {sfx}", f"{disp_lbl} (pairwise)", a, b, rng, groups=sp_grp,
                note="afdb-swissprot.ict (unsupervised quantile-calibrated cross-tree for competitors)",
            )
        for ic_lbl, ic_key in [("ICARUS2 (default)", "ICARUS2 (default)"), ("ICARUS2 (exhaustive)", "ICARUS2 (exhaustive)")]:
            a = sp[f"tree_{rd_key}|{ic_key}"]
            for clbl, ckey in sp_comp_arms:
                b = sp[f"tree_{rd_key}|{ckey}"]
                make_rec(
                    recs, tf_h2h, f"SymTreeH2H::SwissProt546k::{rd_disp}::{ic_lbl}",
                    f"Swiss-Prot 546k ({rd_disp}; {ic_lbl})", "sensitivity_first_fp",
                    "query (fold-group clustered)",
                    f"{ic_lbl} + tree", f"{clbl} + cross-tree (afdb.ict)", a, b, rng, groups=sp_grp,
                    note="shared 546k afdb-swissprot.ict tree",
                )

    return pd.DataFrame(recs)


def compute_all_paired_statistics(out_dir: Path = OUT_DIR):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    lol4k_path, lol2k_path = resolve_lol_swissprot_paths()

    print(f"[1/4] Evaluating Swiss-Prot primary search ({lol4k_path.name})...", flush=True)
    _, sp4k_npz = build_swissprot_eval(lol4k_path, out_dir)

    print("[2/4] Running paired statistical tests across Families A-H...", flush=True)
    base_sp_npz = resolve_legacy_sp2k_npz()
    if base_sp_npz is None and lol2k_path is not None:
        _, base_sp_npz = build_swissprot_eval(lol2k_path, out_dir, prefix="swissprot_cap2000")
    if lol2k_path is not None and base_sp_npz is not None and base_sp_npz.is_file():
        # Preserve exact RNG stream across Families D-H while updating the 22 direct Swiss-Prot 4,000-cap rows
        recs_base = []
        rng_base = np.random.default_rng(SEED)
        run_family_A(recs_base, rng_base)
        run_family_B(recs_base, rng_base)
        run_family_C(recs_base, rng_base, base_sp_npz, lol2k_path, "Foldseek (-e inf, max 2000)", False)
        run_family_D(recs_base, rng_base)
        run_family_E(recs_base, rng_base)
        run_family_F(recs_base, rng_base)
        run_family_G(recs_base, rng_base)
        run_family_H(recs_base, rng_base)
        df_base = pd.DataFrame(recs_base)

        recs_4k = []
        rng_4k = np.random.default_rng(SEED)
        run_family_A(recs_4k, rng_4k)
        run_family_B(recs_4k, rng_4k)
        run_family_C(recs_4k, rng_4k, sp4k_npz, lol4k_path, "Foldseek (-e inf, max 4000)", True)
        df_4k = pd.DataFrame(recs_4k)

        direct_mask = (
            df_4k["bench_family"].astype(str).str.startswith("SwissProt546k::")
            & (
                df_4k["prog_b"].astype(str).str.contains("LoL-align")
                | df_4k["prog_b"].astype(str).str.contains("max 4000")
            )
        )
        idx_direct = df_4k.index[direct_mask]
        df_base.loc[idx_direct, list(df_4k.columns)] = df_4k.loc[idx_direct]
    else:
        recs_base = []
        rng_base = np.random.default_rng(SEED)
        run_family_A(recs_base, rng_base)
        run_family_B(recs_base, rng_base)
        run_family_C(recs_base, rng_base, sp4k_npz, lol4k_path, "Foldseek (-e inf, max 4000)", True)
        run_family_D(recs_base, rng_base)
        run_family_E(recs_base, rng_base)
        run_family_F(recs_base, rng_base)
        run_family_G(recs_base, rng_base)
        run_family_H(recs_base, rng_base)
        df_base = pd.DataFrame(recs_base)

    assert len(df_base) == 1068, f"Expected 1068 base comparisons, got {len(df_base)}"

    # Keep strictly symmetric pairwise/non-tree rows + within-ICARUS tree rows (787 rows)
    asym_mask = np.array([
        (is_tree_label(r["prog_a"]) != is_tree_label(r["prog_b"]))
        and not (is_icarus_label(r["prog_a"]) and is_icarus_label(r["prog_b"]))
        for _, r in df_base.iterrows()
    ], dtype=bool)
    kept = df_base.loc[~asym_mask].copy().reset_index(drop=True)
    assert len(kept) == 787, f"Expected 787 kept rows, got {len(kept)}"

    print("[3/4] Running symmetric family-tree tests across Families I & J...", flush=True)
    tree_stats_dir = locate_tree_stats_dir()
    sym_df = run_families_I_and_J(tree_stats_dir)
    assert len(sym_df) == 975, f"Expected 975 symmetric tree rows, got {len(sym_df)}"

    final = pd.concat([kept, sym_df], ignore_index=True)

    print("[4/4] Computing Benjamini-Hochberg FDR and Holm-Bonferroni adjustments across 1,762 tests...", flush=True)
    schema_cols = [
        "table_family", "bench_family", "benchmark", "metric", "unit",
        "n", "n_nonzero", "n_clusters", "prog_a", "prog_b",
        "mean_a", "mean_b", "diff_abs", "diff_median", "diff_rel_pct",
        "boot_ci_low", "boot_ci_high", "boot_ci_excludes_zero",
        "wilcoxon_p", "perm_signflip_p", "perm_mode", "ttest_p", "boot_2sided_p",
        "cluster_perm_p", "cluster_wilcoxon_p",
        "cluster_boot_ci_low", "cluster_boot_ci_high", "cluster_boot_2sided_p",
        "mcnemar_p", "mcnemar_a1_b0", "mcnemar_a0_b1", "primary_p", "note",
        "q_bh_bench", "p_holm_bench", "q_bh_bench_perm", "q_bh_bench_cluster",
        "q_bh_table", "p_holm_table", "q_bh_table_perm", "q_bh_table_cluster",
        "q_bh_global", "p_holm_global",
    ]
    for c in schema_cols:
        if c not in final.columns:
            final[c] = np.nan

    for col_out_q, col_out_h, group_col in [
        ("q_bh_bench", "p_holm_bench", "bench_family"),
        ("q_bh_table", "p_holm_table", "table_family"),
    ]:
        final[col_out_q] = np.nan
        final[col_out_h] = np.nan
        final[col_out_q + "_perm"] = np.nan
        final[col_out_q + "_cluster"] = np.nan
        for _, gidx in final.groupby(group_col).groups.items():
            idx = list(gidx)
            final.loc[idx, col_out_q] = bh_fdr(final.loc[idx, "primary_p"].to_numpy(dtype=float))
            final.loc[idx, col_out_h] = holm_adj(final.loc[idx, "primary_p"].to_numpy(dtype=float))
            final.loc[idx, col_out_q + "_perm"] = bh_fdr(final.loc[idx, "perm_signflip_p"].to_numpy(dtype=float))
            if final.loc[idx, "cluster_perm_p"].notna().any():
                final.loc[idx, col_out_q + "_cluster"] = bh_fdr(final.loc[idx, "cluster_perm_p"].to_numpy(dtype=float))

    final["q_bh_global"] = bh_fdr(final["primary_p"].to_numpy(dtype=float))
    final["p_holm_global"] = holm_adj(final["primary_p"].to_numpy(dtype=float))
    final = final[schema_cols]

    out_tsv = out_dir / "paired_pvalues_fdr.tsv"
    out_json = out_dir / "paired_pvalues_fdr.json"
    final.to_csv(out_tsv, sep="\t", index=False)

    records = []
    for rec in final.to_dict(orient="records"):
        clean_rec = {}
        for k, v in rec.items():
            if isinstance(v, (float, np.floating)):
                fv = float(v)
                clean_rec[k] = None if (math.isnan(fv) or math.isinf(fv)) else fv
            elif isinstance(v, (np.integer,)):
                clean_rec[k] = int(v)
            elif isinstance(v, (np.bool_,)):
                clean_rec[k] = bool(v)
            elif pd.isna(v):
                clean_rec[k] = None
            else:
                clean_rec[k] = v
        records.append(clean_rec)
    out_json.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {len(final)} x {len(final.columns)} paired tests -> {out_tsv} ({time.time() - t0:.1f}s)", flush=True)
    return out_tsv


def main():
    ap = argparse.ArgumentParser(description="Compute all 1,762 paired statistical comparisons and FDR adjustments.")
    ap.add_argument("-o", "--out-dir", type=Path, default=OUT_DIR, help="Output directory (default: ICARUS_TABLES_OUT or paper/tables/out)")
    args = ap.parse_args()
    compute_all_paired_statistics(args.out_dir)


if __name__ == "__main__":
    main()
