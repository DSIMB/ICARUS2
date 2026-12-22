#!/usr/bin/env python3
"""Swiss-Prot 546k symmetric family-tree and cross-tree transfer evaluation:
1. Reproduces v2.21.0 baseline numbers (ICARUS2 default/fast/exhaustive +/- tree,
   Foldseek, Reseek, LoL-align --max-seqs 4000 primary and --max-seqs 2000 reference).
2. Evaluates cross-tree transfer using ICARUS2's prebuilt 546,223-node `afdb-swissprot.ict`
   tree on competitor search hits after unsupervised empirical-quantile calibration onto
   the `prob_logodds` scale across the 99 query hit lists.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH_DIR = HERE.parent
ROOT = Path(os.environ.get("ICARUS_BENCHMARK_ROOT", HERE.parents[2]))
OUT_DIR = Path(os.environ.get("ICARUS_TREE_OUT", ROOT / "research" / "tree_generality"))

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(BENCH_DIR / "helpers"))
import apply_tree_and_evalue as AT  # noqa: E402
import curves  # noqa: E402

DATA = ROOT / "data"
V221 = DATA / "v221_bench"
IC = V221 / "icarus" / "swissprot"
COMP = V221 / "comp" / "swissprot"


def resolve_lol_swissprot_paths():
    """Locate Swiss-Prot LoL-align --max-seqs 4000 (primary) and --max-seqs 2000 (reference) TSVs."""
    env4 = os.environ.get("ICARUS_SWISSPROT_LOL4K")
    cands4 = ([Path(env4)] if env4 else []) + [
        COMP / "lolalign_max4000.tsv.gz",
        *sorted((ROOT / "research").glob("*/experiments/*lolalign_max4000.tsv.gz")),
        COMP / "lolalign.tsv.gz",
    ]
    lol4k = next((p for p in cands4 if p.is_file()), COMP / "lolalign_max4000.tsv.gz")
    cands2 = [COMP / "lolalign_max2000.tsv.gz", COMP / "lolalign.tsv.gz"]
    lol2k = next((p for p in cands2 if p.is_file() and p != lol4k), cands2[0])
    return lol4k, lol2k


def strip(n):
    n = str(n).split("/")[-1]
    for s in (".gz", ".pdb", ".cif"):
        if n.endswith(s):
            n = n[:-len(s)]
    return n


def load_sp_df(path, qcol, tcol, vcol, larger, header="infer", names=None, transform="raw"):
    d = pd.read_csv(
        path, sep="\t",
        header=0 if header == "infer" else None,
        names=names, dtype=str, keep_default_na=False,
    )
    d = d[d[qcol].astype(str).str.lower() != "query"]
    if "status" in d.columns:
        d = d[d["status"].isin(["ok", ""])]
    if transform == "raw":
        v = pd.to_numeric(d[vcol].replace({"NA": "nan", "": "nan"}), errors="coerce")
        v = v if larger else -v
    elif transform == "neglog10":
        raw = pd.to_numeric(d[vcol].replace({"NA": "nan", "": "nan"}), errors="coerce")
        v = -np.log10(np.maximum(raw, 1e-300))
    elif transform == "lol_logit":
        pr = pd.to_numeric(d["prob"].replace({"NA": "nan", "": "nan"}), errors="coerce")
        ls = pd.to_numeric(d["lolscore"].replace({"NA": "nan", "": "nan"}), errors="coerce")
        pr_c = np.clip(pr, 1e-6, 1.0 - 1e-6)
        v = np.log(pr_c / (1.0 - pr_c)) + 1e-4 * ls
    elif transform == "lol_prob_tb":
        pr = pd.to_numeric(d["prob"].replace({"NA": "nan", "": "nan"}), errors="coerce")
        ls = pd.to_numeric(d["lolscore"].replace({"NA": "nan", "": "nan"}), errors="coerce")
        v = pr + 1e-6 * ls
    else:
        raise ValueError(transform)
    out = pd.DataFrame({"q": d[qcol].map(strip), "t": d[tcol].map(strip), "v": v.to_numpy(np.float64)})
    out = out[np.isfinite(out["v"])].copy()
    out = out.sort_values("v", ascending=False).drop_duplicates(["q", "t"])
    return out


def eval_df(df, qi, tpos, T, F_r1, F_r2, nrel):
    sub = df[df["q"].isin(qi) & df["t"].isin(tpos)]
    R = np.full((len(qi), len(tpos)), np.inf, dtype=np.float64)
    ii = sub["q"].map(qi).to_numpy()
    jj = sub["t"].map(tpos).to_numpy()
    v = sub["v"].to_numpy()
    o = np.argsort(v, kind="stable")
    R[ii[o], jj[o]] = -v[o]
    r1 = float(curves.per_query_first_fp(R, T, F_r1, ties=0.5, nrel=nrel).mean())
    r2 = float(curves.per_query_first_fp(R, T, F_r2, ties=0.5, nrel=nrel).mean())
    return r1, r2, int(np.isfinite(R).sum())


def map_to_ic_scale_unsupervised(comp_df, ic_ref_df):
    """Unsupervised monotone mapping from competitor score -> ICARUS prob_logodds scale
    using empirical quantiles of overlapping (q, t) pairs across the 99 queries."""
    merged = comp_df.merge(ic_ref_df, on=["q", "t"], suffixes=("_c", "_ic"))
    merged = merged[merged["q"] != merged["t"]]
    xc = np.sort(merged["v_c"].to_numpy())
    yic = np.sort(merged["v_ic"].to_numpy())
    ux, inv, counts = np.unique(xc, return_inverse=True, return_counts=True)
    uy = np.bincount(inv, weights=yic) / counts
    out = comp_df.copy()
    out["v_cal"] = np.interp(comp_df["v"].to_numpy(), ux, uy)
    return out, len(merged)


def rerank_with_ict(tree, df, score_col="v_cal", use_joined_if_present=False):
    """Apply exact Tree::place (or Tree::joined) on afdb-swissprot.ict."""
    out_q, out_t, out_v = [], [], []
    n_placed, n_joined = 0, 0
    for q, g in df.groupby("q", sort=False):
        ts = g["t"].to_numpy()
        vs = g[score_col].to_numpy(np.float64)
        t_idx = np.array([tree.idx.get(t, -1) for t in ts], dtype=np.int64)
        valid = (t_idx >= 0) & np.isfinite(vs)
        if not np.any(valid):
            out_q.extend(g["q"].tolist())
            out_t.extend(ts.tolist())
            out_v.extend(vs.tolist())
            continue
        if use_joined_if_present and q in tree.idx:
            tvec = tree.joined(tree.idx[q])
            n_joined += 1
        else:
            lowest = float(np.min(vs[valid]))
            fill = min(lowest, tree.floor)
            sc = np.full(tree.n, fill, dtype=np.float64)
            sc[t_idx[valid]] = vs[valid]
            _, tvec = tree.place(sc)
            n_placed += 1
        new_v = vs.copy()
        tv = tvec[t_idx[valid]]
        ok2 = np.isfinite(tv)
        vi = np.flatnonzero(valid)[ok2]
        new_v[vi] = 0.5 * (vs[vi] + tv[ok2])
        out_q.extend(g["q"].tolist())
        out_t.extend(ts.tolist())
        out_v.extend(new_v.tolist())
    return pd.DataFrame({"q": out_q, "t": out_t, "v": out_v}), n_placed, n_joined


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lab = np.load(DATA / "evalue" / "next" / "partB" / "labels.npz", allow_pickle=True)
    qn = [str(x) for x in np.load(DATA / "precluster" / "step2" / "leads" / "truth_B.npz")["names"]]
    qpos = {str(q): k for k, q in enumerate(lab["queries"])}
    tpos = {str(t): k for k, t in enumerate(lab["targets"])}
    rows = [qpos[q] for q in qn]
    T = lab["TA"][rows]
    F_r1 = lab["R1"][rows]
    F_r2 = lab["R2"][rows]
    nrel = T.sum(1).astype(float)
    qi = {q: i for i, q in enumerate(qn)}

    print("Loading afdb-swissprot.ict (546k nodes)...", flush=True)
    tree = AT.Tree(AT.load_ict(IC / "db.ict"))
    q_in_tree = sum(1 for q in qn if q in tree.idx)
    print(f"Loaded tree: n={tree.n:,}, floor={tree.floor:.4f}, queries_in_tree={q_in_tree}/{len(qn)} ({time.time()-t0:.1f}s)", flush=True)

    ic_def = load_sp_df(IC / "default_tree.tsv", "query", "target", "prob_logodds", True)
    ic_def_tree = load_sp_df(IC / "default_tree.tsv", "query", "target", "tree", True)
    ic_exh = load_sp_df(IC / "exhaustive_tree.tsv", "query", "target", "prob_logodds", True)
    ic_exh_tree = load_sp_df(IC / "exhaustive_tree.tsv", "query", "target", "tree", True)
    ic_fast = load_sp_df(IC / "fast_tree.tsv", "query", "target", "prob_logodds", True)
    ic_fast_tree = load_sp_df(IC / "fast_tree.tsv", "query", "target", "tree", True)

    results = []

    def rec_eval(name, df, note=""):
        r1, r2, npairs = eval_df(df, qi, tpos, T, F_r1, F_r2, nrel)
        results.append({"method": name, "R1_other_folds": r1, "R2_lookalikes": r2, "labelled_pairs": npairs, "note": note})
        print(f"  {name:46s} | R1={r1:.4f} | R2={r2:.4f} | pairs={npairs:6d} {note}", flush=True)

    rec_eval("ICARUS2 --fast (pairwise)", ic_fast)
    rec_eval("ICARUS2 --fast + tree (published)", ic_fast_tree)
    rec_eval("ICARUS2 (default, pairwise)", ic_def)
    rec_eval("ICARUS2 (default) + tree (published)", ic_def_tree)
    ic_def_re, np1, _ = rerank_with_ict(tree, ic_def.assign(v_cal=ic_def["v"]), score_col="v_cal", use_joined_if_present=False)
    rec_eval("ICARUS2 (default) + afdb.ict [place check]", ic_def_re, f"(placed={np1})")
    rec_eval("ICARUS2 (exhaustive, pairwise)", ic_exh)
    rec_eval("ICARUS2 (exhaustive) + tree (published)", ic_exh_tree)

    lol4k_path, lol2k_path = resolve_lol_swissprot_paths()
    comps = [
        ("LoL-align 2k (lolscore)", lol2k_path, "query", "target", "lolscore", True, "infer", None, "raw"),
        ("LoL-align 2k (logit prob)", lol2k_path, "query", "target", ("prob", "lolscore"), True, "infer", None, "lol_logit"),
        ("LoL-align 4k (lolscore)", lol4k_path, "query", "target", "lolscore", True, "infer", None, "raw"),
        ("LoL-align 4k (logit prob)", lol4k_path, "query", "target", ("prob", "lolscore"), True, "infer", None, "lol_logit"),
        ("Foldseek (-log10 E)", COMP / "foldseek.m8.gz", 0, 1, 2, True, None, list(range(17)), "neglog10"),
        ("Foldseek (bits)", COMP / "foldseek.m8.gz", 0, 1, 3, True, None, list(range(17)), "raw"),
        ("Reseek (-log10 P)", COMP / "reseek.sensitive.fold.tsv.gz", 0, 1, 2, True, None, [0, 1, 2, 3], "neglog10"),
    ]

    for cname, path, qc, tc, vc, lg, hdr, cols, tf in comps:
        if not path.exists():
            print(f"  MISSING: {path}")
            continue
        df = load_sp_df(path, qc, tc, vc, lg, header=hdr, names=cols, transform=tf)
        df = df[df["q"].isin(qi)].copy()
        rec_eval(f"{cname} [pairwise]", df)

        cal_df, n_ov = map_to_ic_scale_unsupervised(df, ic_def)
        rr_p, _, _ = rerank_with_ict(tree, cal_df, score_col="v_cal", use_joined_if_present=False)
        rec_eval(f"{cname} + afdb.ict [place]", rr_p, f"(cal_ov={n_ov})")
        rec_eval(f"{cname} [cal-only sanity]", cal_df[["q", "t"]].assign(v=cal_df["v_cal"]))

    out_tsv = OUT_DIR / "results_swissprot.tsv"
    pd.DataFrame(results).to_csv(out_tsv, sep="\t", index=False, float_format="%.6f")
    (OUT_DIR / "results_swissprot.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {len(results)} rows -> {out_tsv} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
