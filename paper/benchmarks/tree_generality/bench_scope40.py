#!/usr/bin/env python3
"""Competitor + Own-Tree benchmark runner on full SCOPe40 (11,211 domains,
3,566 queries, canonical 712 held-out / 689 scored leave-out queries).

Evaluates UPGMA family-tree reranking across ICARUS2, TM-align, LoL-align, DALI,
Foldseek, and Reseek under both consensus metafold and strict SCOP fold rules
(unweighted per-query and equal-group weighted).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH_DIR = HERE.parent
ROOT = Path(os.environ.get("ICARUS_BENCHMARK_ROOT", HERE.parents[2]))
OUT_DIR = Path(os.environ.get("ICARUS_TREE_OUT", ROOT / "research" / "tree_generality"))
S40DIR = Path(os.environ.get("ICARUS_SCOPE40_TREE_INPUTS", ROOT / "research" / "tree_generality" / "scope40_all11k"))

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(BENCH_DIR / "leaveout_tree"))
sys.path.insert(0, str(BENCH_DIR / "helpers"))
import apply_tree_and_evalue as AT  # noqa: E402
import score_leaveout as SL  # noqa: E402

DATA = ROOT / "data"
IC40 = DATA / "v221_bench" / "icarus" / "scope40"
LO40 = DATA / "v221_bench" / "leaveout_tree" / "scope40"
FS40 = DATA / "v221_bench" / "comp" / "scope40_foldseek"
LOL40 = DATA / "lolalign" / "scope40"
DL40 = DATA / "lolalign" / "download" / "scope_results"


def ensure_tree_rerank_bin() -> Path:
    import shutil
    env_bin = os.environ.get("TREE_RERANK_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    rs_src = HERE / "tree_rerank.rs"
    bin_path = Path(tempfile.gettempdir()) / f"icarus2_tree_rerank_{os.getuid()}"
    if not bin_path.is_file() or bin_path.stat().st_mtime < rs_src.stat().st_mtime:
        rustc = shutil.which("rustc") or str(Path.home() / ".cargo" / "bin" / "rustc")
        if Path(rustc).is_file():
            subprocess.run([rustc, "--edition", "2021", "-C", "opt-level=3", str(rs_src), "-o", str(bin_path)], check=True)
        elif (OUT_DIR / "tree_rerank").is_file():
            return OUT_DIR / "tree_rerank"
        else:
            raise FileNotFoundError("rustc not found in PATH or ~/.cargo/bin; set TREE_RERANK_BIN")
    return bin_path


def strip_pdb(s):
    s = str(s).strip()
    return s[:-4] if s.endswith(".pdb") else s


def run_tree_rerank(n, gu, gv, gs, gd, qu, qv, qs,
                    mode="placed", heldout_idx=None,
                    k_cand=100, fam_thresh=None, described_min=0.5,
                    missing_floor=None):
    bin_path = ensure_tree_rerank_bin()
    with tempfile.TemporaryDirectory(prefix="trs40_") as td:
        td = Path(td)
        gp = td / "graph.bin"
        qp = td / "queries.bin"
        op = td / "out.bin"

        gdtype = np.dtype([("u", "<u4"), ("v", "<u4"), ("s", "<f8"), ("d", "<f8")])
        g_arr = np.empty(len(gu), dtype=gdtype)
        g_arr["u"] = gu
        g_arr["v"] = gv
        g_arr["s"] = gs
        g_arr["d"] = gd if gd is not None else np.ones(len(gu), dtype=np.float64)
        g_arr.tofile(gp)

        qdtype = np.dtype([("q", "<u4"), ("t", "<u4"), ("s", "<f8")])
        q_arr = np.empty(len(qu), dtype=qdtype)
        q_arr["q"] = qu
        q_arr["t"] = qv
        q_arr["s"] = qs
        q_arr.tofile(qp)

        cmd = [
            str(bin_path), "--n", str(n),
            "--graph", str(gp), "--queries", str(qp), "--out", str(op),
            "--mode", mode, "--k", str(k_cand), "--described-min", str(described_min),
        ]
        if fam_thresh is not None:
            cmd += ["--fam-thresh", str(fam_thresh)]
        if missing_floor is not None:
            cmd += ["--missing-floor", str(missing_floor)]
        if heldout_idx is not None:
            hp = td / "heldout.txt"
            hp.write_text("\n".join(str(int(x)) for x in heldout_idx) + "\n")
            cmd += ["--heldout", str(hp)]

        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        meta = {}
        for line in (proc.stdout + "\n" + proc.stderr).splitlines():
            if "DONE " in line or "[tree_rerank]" in line:
                for tok in line.split():
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        meta[k] = v
        out = np.fromfile(op, dtype="<f8")
        assert len(out) == len(qu)
        return out, meta


def _group_weighted_mean(vals, groups):
    """Equal-group weighted mean (mean over groups of mean over queries in each group)."""
    sums = {}
    cnts = {}
    for v, g in zip(vals, groups):
        sums[g] = sums.get(g, 0.0) + float(v)
        cnts[g] = cnts.get(g, 0) + 1
    if not sums:
        return float("nan")
    return float(np.mean([sums[g] / cnts[g] for g in sums]))


def eval_scope_fast(qu, qv, scores, names, queries, targets, look, mf):
    """Canonical SCOPe40 scorer (exact parity with score_leaveout.scope_score)."""
    n = len(names)
    pos = {nm: i for i, nm in enumerate(names)}
    fam, sf, fo, me = SL.scope_classes(look, mf)
    den = SL.scope_denoms(queries, targets, look, mf)
    counted = [q for q in queries if den[q][0] > 0 and den[q][1] > 0 and den[q][2] > 0]
    n_c = len(counted)
    q_to_c = np.full(n, -1, dtype=np.int32)
    for ci, q in enumerate(counted):
        q_to_c[pos[q]] = ci
    t_ok = np.zeros(n, dtype=bool)
    for t in targets:
        t_ok[pos[t]] = True

    def encode_map(m):
        u = {g: i for i, g in enumerate(sorted(set(m.values())))}
        return np.array([u[m[nm]] for nm in names], dtype=np.int32)

    fam_c = encode_map(fam)
    sf_c = encode_map(sf)
    fo_c = encode_map(fo)
    me_c = encode_map(me)

    c_idx = q_to_c[qu]
    keep = (c_idx >= 0) & t_ok[qv] & (qu != qv) & np.isfinite(scores)
    qu_k = qu[keep]
    qv_k = qv[keep]
    ci_k = c_idx[keep]
    sc_k = scores[keep]

    if len(qu_k) > 0:
        pair_key = qu_k.astype(np.uint64) * np.uint64(n) + qv_k.astype(np.uint64)
        o_dedup = np.lexsort((-sc_k, pair_key))
        pk_s = pair_key[o_dedup]
        first = np.empty(len(pk_s), dtype=bool)
        first[0] = True
        first[1:] = pk_s[1:] != pk_s[:-1]
        sel = o_dedup[first]
        qu_k = qu_k[sel]
        qv_k = qv_k[sel]
        ci_k = ci_k[sel]
        sc_k = sc_k[sel]

    cls = np.full(len(qu_k), 4, dtype=np.int8)
    cls[me_c[qu_k] == me_c[qv_k]] = 3
    cls[fo_c[qu_k] == fo_c[qv_k]] = 2
    cls[sf_c[qu_k] == sf_c[qv_k]] = 1
    cls[fam_c[qu_k] == fam_c[qv_k]] = 0
    wrong = (cls == 4).astype(np.int8)

    counts = np.zeros((n_c, 4), dtype=np.int32)
    if len(qu_k) > 0:
        order = np.lexsort((-wrong, -sc_k, ci_k))
        ci_s = ci_k[order]
        cls_s = cls[order]
        w_s = wrong[order]
        starts = np.flatnonzero(np.r_[True, ci_s[1:] != ci_s[:-1]])
        ends = np.r_[starts[1:], len(ci_s)]
        for a, b in zip(starts, ends):
            q_c = int(ci_s[a])
            w_slice = w_s[a:b]
            w_pos = np.flatnonzero(w_slice)
            cut = int(w_pos[0]) if len(w_pos) > 0 else (b - a)
            if cut > 0:
                bc = np.bincount(cls_s[a:a + cut], minlength=4)
                counts[q_c, :4] = bc[:4]

    arr = np.zeros((n_c, 3), dtype=np.float64)
    meta_vals = np.full(n_c, np.nan, dtype=np.float64)
    for ci, q in enumerate(counted):
        nf, ns, no, nm = den[q]
        arr[ci, 0] = counts[ci, 0] / nf
        arr[ci, 1] = counts[ci, 1] / ns
        arr[ci, 2] = counts[ci, 2] / no
        if nm > 0:
            meta_vals[ci] = counts[ci, 3] / nm

    w_fam = _group_weighted_mean(arr[:, 0], [fam[q] for q in counted])
    w_sf = _group_weighted_mean(arr[:, 1], [sf[q] for q in counted])
    w_fo = _group_weighted_mean(arr[:, 2], [fo[q] for q in counted])
    ok_m = np.isfinite(meta_vals)
    w_me = _group_weighted_mean(meta_vals[ok_m], [me[q] for q, ok in zip(counted, ok_m) if ok]) if np.any(ok_m) else float("nan")
    return {
        "n_q": n_c,
        "fam": float(arr[:, 0].mean()),
        "sfam": float(arr[:, 1].mean()),
        "fold": float(arr[:, 2].mean()),
        "meta": float(np.nanmean(meta_vals)) if np.any(ok_m) else float("nan"),
        "w_fam": float(w_fam), "w_sfam": float(w_sf), "w_fold": float(w_fo), "w_meta": float(w_me),
    }


def _dedup_top_k(nbr, sc, desc, k):
    if len(nbr) == 0:
        return nbr, sc, desc
    o = np.lexsort((-sc, nbr))
    nbr_s = nbr[o]
    first = np.empty(len(nbr_s), dtype=bool)
    first[0] = True
    first[1:] = nbr_s[1:] != nbr_s[:-1]
    sel = o[first]
    nbr_u = nbr[sel]
    sc_u = sc[sel]
    desc_u = desc[sel] if desc is not None else None
    if len(sc_u) > k:
        idx = np.argpartition(-sc_u, k)[:k]
        nbr_u = nbr_u[idx]
        sc_u = sc_u[idx]
        if desc_u is not None:
            desc_u = desc_u[idx]
    return nbr_u, sc_u, desc_u


def load_tsv_edges(paths, pos, qcol, tcol, vcol, larger, header=None, dcol=None, transform="raw",
                   keep_q_set=None, top_k_per_u=None, random_pair_keys=None, keep_self=False):
    n = len(pos)
    us, vs, ss, ds = [], [], [], []
    if top_k_per_u is not None:
        rset = set(random_pair_keys) if random_pair_keys else set()
        out_v = [[] for _ in range(n)]
        out_s = [[] for _ in range(n)]
        out_d = [[] for _ in range(n)] if dcol is not None else None
        in_u = [[] for _ in range(n)]
        in_s = [[] for _ in range(n)]
        in_d = [[] for _ in range(n)] if dcol is not None else None
        r_u, r_v, r_s, r_d = [], [], [], []
        q_u, q_v, q_s = [], [], []
        min_edge = None

    for path in paths:
        if header == 0:
            want = {qcol, tcol}
            want.update(vcol if isinstance(vcol, (tuple, list)) else [vcol])
            if dcol is not None:
                want.update(dcol if isinstance(dcol, (tuple, list)) else [dcol])
            usecols = lambda c: c in want  # noqa: E731
            kw = dict(sep="\t", dtype=str, keep_default_na=False, chunksize=4_000_000, usecols=usecols)
        else:
            want = [qcol, tcol] + (list(vcol) if isinstance(vcol, (tuple, list)) else [vcol])
            kw = dict(sep="\t", header=None, dtype=str, keep_default_na=False, chunksize=4_000_000, usecols=sorted(set(want)))

        cache = {}
        def map_idx(col):
            for x in pd.unique(col):
                if x not in cache:
                    xs = strip_pdb(x)
                    cache[x] = pos.get(xs, -1)
            return col.map(cache).to_numpy(np.int64)

        for ch in pd.read_csv(path, **kw):
            if header is None:
                ch = ch[ch[qcol].str.lower() != "query"]
            qi = map_idx(ch[qcol])
            ti = map_idx(ch[tcol])
            ok = (qi >= 0) & (ti >= 0) if keep_self else ((qi >= 0) & (ti >= 0) & (qi != ti))
            if not np.any(ok):
                continue
            qi, ti = qi[ok], ti[ok]
            sub = ch.loc[ok]
            if transform == "raw":
                raw = pd.to_numeric(sub[vcol].replace({"NA": "nan", "": "nan"}), errors="coerce").to_numpy(np.float64)
                raw = np.where(raw <= -1e8, np.nan, raw)
                val = raw if larger else -raw
            elif transform == "neglog10":
                raw = pd.to_numeric(sub[vcol].replace({"NA": "nan", "": "nan"}), errors="coerce").to_numpy(np.float64)
                val = -np.log10(np.maximum(raw, 1e-300))
            elif transform == "lol_logit":
                pr = pd.to_numeric(sub["prob"].replace({"NA": "nan", "": "nan"}), errors="coerce").to_numpy(np.float64)
                ls = pd.to_numeric(sub["lolscore"].replace({"NA": "nan", "": "nan"}), errors="coerce").to_numpy(np.float64)
                pr_c = np.clip(pr, 1e-6, 1.0 - 1e-6)
                val = np.log(pr_c / (1.0 - pr_c)) + 1e-4 * ls
            else:
                raise ValueError(transform)

            fin = np.isfinite(val)
            if not np.any(fin):
                continue
            qi, ti, val = qi[fin].astype(np.uint32), ti[fin].astype(np.uint32), val[fin]

            if dcol is not None:
                if isinstance(dcol, (tuple, list)):
                    d1 = pd.to_numeric(sub[dcol[0]].replace({"NA": "nan", "": "nan"}), errors="coerce").to_numpy(np.float64)[fin]
                    d2 = pd.to_numeric(sub[dcol[1]].replace({"NA": "nan", "": "nan"}), errors="coerce").to_numpy(np.float64)[fin]
                    dv = np.where(np.isfinite(d1) & np.isfinite(d2), np.minimum(d1, d2), 0.0)
                else:
                    dv = pd.to_numeric(sub[dcol].replace({"NA": "nan", "": "nan"}), errors="coerce").to_numpy(np.float64)[fin]
                    dv = np.where(np.isfinite(dv), dv, 0.0)
            else:
                dv = None

            if top_k_per_u is None:
                if keep_q_set is not None:
                    qm = np.isin(qi, list(keep_q_set))
                    qi, ti, val = qi[qm], ti[qm], val[qm]
                    if dv is not None:
                        dv = dv[qm]
                us.append(qi); vs.append(ti); ss.append(val)
                if dv is not None:
                    ds.append(dv)
            else:
                if keep_q_set is not None:
                    qm = np.isin(qi, keep_q_set)
                    if np.any(qm):
                        q_u.append(qi[qm]); q_v.append(ti[qm]); q_s.append(val[qm])
                ns = qi != ti
                if not np.any(ns):
                    continue
                gqi, gti, gval = qi[ns], ti[ns], val[ns]
                gdv = dv[ns] if dv is not None else None

                im = int(np.argmin(gval))
                if min_edge is None or gval[im] < min_edge[0]:
                    min_edge = (float(gval[im]), int(gqi[im]), int(gti[im]), float(gdv[im]) if gdv is not None else 1.0)

                if rset:
                    a_ = np.minimum(gqi, gti).astype(np.uint64)
                    b_ = np.maximum(gqi, gti).astype(np.uint64)
                    keys = (a_ << 32) | b_
                    rm = np.isin(keys, list(rset))
                    if np.any(rm):
                        r_u.append(gqi[rm]); r_v.append(gti[rm]); r_s.append(gval[rm])
                        if gdv is not None:
                            r_d.append(gdv[rm])

                order = np.argsort(gqi, kind="mergesort")
                s_u, s_v, s_val = gqi[order], gti[order], gval[order]
                s_dv = gdv[order] if gdv is not None else None
                starts = np.flatnonzero(np.r_[True, s_u[1:] != s_u[:-1]])
                ends = np.r_[starts[1:], len(s_u)]
                for a_i, b_i in zip(starts, ends):
                    u = int(s_u[a_i])
                    tv, sv, dsl = _dedup_top_k(s_v[a_i:b_i], s_val[a_i:b_i], (s_dv[a_i:b_i] if s_dv is not None else None), top_k_per_u)
                    out_v[u].append(tv); out_s[u].append(sv)
                    if out_d is not None:
                        out_d[u].append(dsl)

                order = np.argsort(gti, kind="mergesort")
                s_u, s_v, s_val = gqi[order], gti[order], gval[order]
                s_dv = gdv[order] if gdv is not None else None
                starts = np.flatnonzero(np.r_[True, s_v[1:] != s_v[:-1]])
                ends = np.r_[starts[1:], len(s_v)]
                for a_i, b_i in zip(starts, ends):
                    v = int(s_v[a_i])
                    uv, sv, dsl = _dedup_top_k(s_u[a_i:b_i], s_val[a_i:b_i], (s_dv[a_i:b_i] if s_dv is not None else None), top_k_per_u)
                    in_u[v].append(uv); in_s[v].append(sv)
                    if in_d is not None:
                        in_d[v].append(dsl)

    if top_k_per_u is None:
        return (
            np.concatenate(us), np.concatenate(vs), np.concatenate(ss),
            (np.concatenate(ds) if ds else None),
        )
    gu, gv, gs, gd = [], [], [], []
    for u in range(n):
        if out_v[u]:
            tv = np.concatenate(out_v[u])
            sv = np.concatenate(out_s[u])
            dvu = np.concatenate(out_d[u]) if out_d is not None else None
            tv, sv, dvu = _dedup_top_k(tv, sv, dvu, top_k_per_u)
            gu.append(np.full(len(tv), u, dtype=np.uint32))
            gv.append(tv); gs.append(sv)
            if dvu is not None:
                gd.append(dvu)
        if in_u[u]:
            uv = np.concatenate(in_u[u])
            sv = np.concatenate(in_s[u])
            dvu = np.concatenate(in_d[u]) if in_d is not None else None
            uv, sv, dvu = _dedup_top_k(uv, sv, dvu, top_k_per_u)
            gu.append(uv)
            gv.append(np.full(len(uv), u, dtype=np.uint32))
            gs.append(sv)
            if dvu is not None:
                gd.append(dvu)
    if r_u:
        gu.extend(r_u); gv.extend(r_v); gs.extend(r_s)
        if out_d is not None:
            gd.extend(r_d)
    if min_edge is not None:
        gu.append(np.array([min_edge[1]], dtype=np.uint32))
        gv.append(np.array([min_edge[2]], dtype=np.uint32))
        gs.append(np.array([min_edge[0]], dtype=np.float64))
        if out_d is not None:
            gd.append(np.array([min_edge[3]], dtype=np.float64))

    gu_a = np.concatenate(gu)
    gv_a = np.concatenate(gv)
    gs_a = np.concatenate(gs)
    gd_a = np.concatenate(gd) if gd else None
    dkey = gu_a.astype(np.uint64) * np.uint64(n) + gv_a.astype(np.uint64)
    o = np.lexsort((-gs_a, dkey))
    dk_s = dkey[o]
    first = np.empty(len(dk_s), dtype=bool)
    first[0] = True
    first[1:] = dk_s[1:] != dk_s[:-1]
    sel = o[first]
    gu_a, gv_a, gs_a = gu_a[sel], gv_a[sel], gs_a[sel]
    if gd_a is not None:
        gd_a = gd_a[sel]
    return (
        (gu_a, gv_a, gs_a, gd_a),
        (np.concatenate(q_u), np.concatenate(q_v), np.concatenate(q_s)),
    )


def splitmix64_keys(n, count=3000, seed=20261112):
    mask = (1 << 64) - 1
    s = seed & mask
    def nxt():
        nonlocal s
        s = (s + 0x9e3779b97f4a7c15) & mask
        z = s
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & mask
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & mask
        return z ^ (z >> 31)
    out = set()
    while len(out) < count:
        a = nxt() % n
        b = nxt() % n
        if a == b:
            continue
        if a > b:
            a, b = b, a
        out.add((a << 32) | b)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="+", choices=["icarus", "lolalign", "foldseek", "dali", "tmalign", "reseek", "all"])
    ap.add_argument("--out-prefix", default="results_scope40")
    args = ap.parse_args()
    want = ["icarus", "lolalign", "foldseek", "dali", "tmalign", "reseek"] if "all" in args.methods else args.methods

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    look = SL.scop()
    names = list(look.keys())
    n = len(names)
    pos = {nm: i for i, nm in enumerate(names)}
    q3566 = SL.names_of(LOL40 / "queries.txt")
    q3566_idx = np.array([pos[q] for q in q3566], dtype=np.uint32)
    held_names = SL.names_of(LO40 / "heldout.names")
    held_set = set(held_names)
    held_idx = np.array([pos[q] for q in held_names], dtype=np.uint32)
    red_names = [nm for nm in names if nm not in held_set]

    mf_meta = SL.metamap(strict=False)
    mf_strict = SL.metamap(strict=True)

    rkeys = splitmix64_keys(n, 3000)
    red_idx_list = [i for i, nm in enumerate(names) if nm not in held_set]
    for rk in splitmix64_keys(len(red_idx_list), 3000):
        a = red_idx_list[rk >> 32]
        b = red_idx_list[rk & 0xffffffff]
        if a > b:
            a, b = b, a
        rkeys.add((a << 32) | b)

    results = []

    def record(method, regime, rule, sc, floor=None):
        rec = {
            "method": method, "regime": regime, "rule": rule,
            "n_q": sc["n_q"],
            "fam": sc["fam"], "sfam": sc["sfam"], "fold": sc["fold"], "meta": sc["meta"],
            "w_fam": sc["w_fam"], "w_sfam": sc["w_sfam"], "w_fold": sc["w_fold"], "w_meta": sc["w_meta"],
            "floor": floor,
        }
        results.append(rec)
        print(
            f"  {method:42s} | {regime:14s} | {rule:6s} | "
            f"F={sc['fam']:.4f} SF={sc['sfam']:.4f} Fo={sc['fold']:.4f} M={sc['meta']:.4f} "
            f"(wFo={sc['w_fold']:.4f})" + (f" fl={floor:.3f}" if floor is not None and math.isfinite(floor) else ""),
            flush=True,
        )

    def run_all_modes(label, gu, gv, gs, gd, qu, qv, qs, configs):
        held_mask = np.zeros(n, dtype=bool)
        held_mask[held_idx] = True
        lo_m = held_mask[qu] & (~held_mask[qv])
        lo_qu, lo_qv, lo_qs = qu[lo_m], qv[lo_m], qs[lo_m]

        for rule, mf in (("meta", mf_meta), ("strict", mf_strict)):
            record(f"{label} [pairwise]", "full_3566", rule, eval_scope_fast(qu, qv, qs, names, q3566, names, look, mf))
            record(f"{label} [pairwise]", "leaveout_689", rule, eval_scope_fast(lo_qu, lo_qv, lo_qs, names, held_names, red_names, look, mf))

        for cfg_name, fth, d_arr, mfloor in configs:
            out_p, meta_p = run_tree_rerank(n, gu, gv, gs, d_arr, qu, qv, qs, mode="placed", fam_thresh=fth, missing_floor=mfloor)
            fl = float(meta_p.get("floor", "nan"))
            for rule, mf in (("meta", mf_meta), ("strict", mf_strict)):
                record(f"{label} [{cfg_name}]", "full_placed", rule, eval_scope_fast(qu, qv, out_p, names, q3566, names, look, mf), fl)

            out_j, _ = run_tree_rerank(n, gu, gv, gs, d_arr, qu, qv, qs, mode="joined", fam_thresh=fth, missing_floor=mfloor)
            for rule, mf in (("meta", mf_meta), ("strict", mf_strict)):
                record(f"{label} [{cfg_name}]", "full_joined", rule, eval_scope_fast(qu, qv, out_j, names, q3566, names, look, mf), fl)

            out_lo, meta_lo = run_tree_rerank(n, gu, gv, gs, d_arr, lo_qu, lo_qv, lo_qs, mode="leaveout", heldout_idx=held_idx, fam_thresh=fth, missing_floor=mfloor)
            fl_lo = float(meta_lo.get("floor", "nan"))
            for rule, mf in (("meta", mf_meta), ("strict", mf_strict)):
                record(f"{label} [{cfg_name}]", "leaveout_689", rule, eval_scope_fast(lo_qu, lo_qv, out_lo, names, held_names, red_names, look, mf), fl_lo)

    if "icarus" in want:
        print("\n=== SCOPe40: ICARUS2 (published verification + direct Tree::place / tree_rerank parity) ===", flush=True)
        for tag, path, vcol in [
            ("ICARUS2 exh [pairwise]", IC40 / "exhaustive_tree.tsv", "prob_logodds"),
            ("ICARUS2 exh [official tree]", IC40 / "exhaustive_tree.tsv", "tree"),
            ("ICARUS2 def [pairwise]", IC40 / "default_tree.tsv", "prob_logodds"),
            ("ICARUS2 def [official tree]", IC40 / "default_tree.tsv", "tree"),
        ]:
            qu, qv, qs, _ = load_tsv_edges([path], pos, "query", "target", vcol, True, header=0, keep_self=True)
            for rule, mf in (("meta", mf_meta), ("strict", mf_strict)):
                record(tag, "full_3566", rule, eval_scope_fast(qu, qv, qs, names, q3566, names, look, mf))
            if tag == "ICARUS2 exh [pairwise]":
                db_t = AT.Tree(AT.load_ict(IC40 / "db.ict"))
                db_map = np.array([db_t.idx[nm] for nm in names], dtype=np.int64)
                out_place = np.empty_like(qs)
                order = np.argsort(qu, kind="mergesort")
                qu_s, qv_s, qs_s = qu[order], qv[order], qs[order]
                starts = np.flatnonzero(np.r_[True, qu_s[1:] != qu_s[:-1]])
                ends = np.r_[starts[1:], len(qu_s)]
                out_s = np.empty_like(qs_s)
                for a_i, b_i in zip(starts, ends):
                    vs_q = qs_s[a_i:b_i]
                    ti_q = db_map[qv_s[a_i:b_i]]
                    fill = min(float(np.min(vs_q)), db_t.floor)
                    sc = np.full(db_t.n, fill, dtype=np.float64)
                    sc[ti_q] = vs_q
                    _, tv = db_t.place(sc)
                    out_s[a_i:b_i] = 0.5 * (vs_q + tv[ti_q])
                out_place[order] = out_s
                for rule, mf in (("meta", mf_meta), ("strict", mf_strict)):
                    record("ICARUS2 exh [db.ict Tree::place parity]", "full_placed", rule, eval_scope_fast(qu, qv, out_place, names, q3566, names, look, mf), db_t.floor)
                (gu_ic, gv_ic, gs_ic, _), _ = load_tsv_edges(
                    [IC40 / "exhaustive_tree.tsv"], pos, "query", "target", "prob_logodds", True, header=0,
                    keep_q_set=q3566_idx, top_k_per_u=200, random_pair_keys=rkeys, keep_self=True,
                )
                out_tr, meta_tr = run_tree_rerank(n, gu_ic, gv_ic, gs_ic, None, qu, qv, qs, mode="placed")
                fl_tr = float(meta_tr.get("floor", "nan"))
                for rule, mf in (("meta", mf_meta), ("strict", mf_strict)):
                    record("ICARUS2 exh [tree_rerank 3.5k-graph 1-stage]", "full_placed", rule, eval_scope_fast(qu, qv, out_tr, names, q3566, names, look, mf), fl_tr)
                del gu_ic, gv_ic, gs_ic, out_place, out_tr
            del qu, qv, qs

        for tag, path, vcol in [
            ("ICARUS2 exh [LO pairwise]", SL.exh(LO40), "prob_logodds"),
            ("ICARUS2 exh [LO official tree]", SL.exh(LO40), "tree"),
            ("ICARUS2 def [LO pairwise]", LO40 / "default_tree.tsv", "prob_logodds"),
            ("ICARUS2 def [LO official tree]", LO40 / "default_tree.tsv", "tree"),
        ]:
            qu, qv, qs, _ = load_tsv_edges([path], pos, "query", "target", vcol, True, header=0)
            for rule, mf in (("meta", mf_meta), ("strict", mf_strict)):
                record(tag, "leaveout_689", rule, eval_scope_fast(qu, qv, qs, names, held_names, red_names, look, mf))
            del qu, qv, qs

    if "lolalign" in want:
        print("\n=== SCOPe40: LoL-align 463739e (11,211-node own tree) ===", flush=True)
        lol_miss = S40DIR / "lolalign_missing_7k.tsv"
        paths = [LOL40 / "lolalign.tsv.gz"] + ([lol_miss] if lol_miss.exists() else [])
        (gu, gv, gs, gd), (qu, qv, qs) = load_tsv_edges(
            paths, pos, "query", "target", "lolscore", True, header=0,
            dcol=("qtmscore", "ttmscore"),
            keep_q_set=q3566_idx, top_k_per_u=200, random_pair_keys=rkeys, keep_self=True,
        )
        run_all_modes("LoL-align (lolscore)", gu, gv, gs, gd, qu, qv, qs, [
            ("1-stage", None, None, None),
            ("2-stage fam=0.55", 0.55, gd, None),
        ])
        del gu, gv, gs, gd, qu, qv, qs

        (gu, gv, gs, gd), (qu, qv, qs) = load_tsv_edges(
            paths, pos, "query", "target", ("prob", "lolscore"), True, header=0,
            dcol=("qtmscore", "ttmscore"),
            transform="lol_logit", keep_q_set=q3566_idx, top_k_per_u=200, random_pair_keys=rkeys, keep_self=True,
        )
        run_all_modes("LoL-align (logit prob)", gu, gv, gs, gd, qu, qv, qs, [
            ("1-stage", None, None, None),
            ("2-stage fam=8.0", 8.0, gd, None),
        ])
        del gu, gv, gs, gd, qu, qv, qs

    if "foldseek" in want:
        print("\n=== SCOPe40: Foldseek 463739e (11,211-node own tree) ===", flush=True)
        fs_all = S40DIR / "foldseek_463739e_all11k_def.m8"
        for score_name, col, tf, mfloors in [
            ("Foldseek def (-log10 E)", 10, "neglog10", [("1-stage miss=-1.0", -1.0)]),
            ("Foldseek def (bits)", 11, "raw", [("1-stage miss=0.0", 0.0)]),
        ]:
            gu, gv, gs, _ = load_tsv_edges([fs_all], pos, 0, 1, col, True, header=None, transform=tf, keep_self=False)
            qu, qv, qs, _ = load_tsv_edges([FS40 / "foldseek.default.m8"], pos, 0, 1, col, True, header=None, transform=tf, keep_self=True)
            cfgs = [(cn, None, None, mf_) for cn, mf_ in mfloors]
            run_all_modes(score_name, gu, gv, gs, None, qu, qv, qs, cfgs)
            del gu, gv, gs, qu, qv, qs

        for score_name, col, tf, mfloors in [
            ("Foldseek exh (-log10 E)", 10, "neglog10", [("1-stage", None)]),
            ("Foldseek exh (bits)", 11, "raw", [("1-stage miss=0.0", 0.0), ("1-stage min_obs", None)]),
        ]:
            (gu, gv, gs, _), _ = load_tsv_edges(
                [FS40 / "foldseek.exhaustive.m8", fs_all], pos, 0, 1, col, True, header=None, transform=tf,
                keep_q_set=q3566_idx, top_k_per_u=200, random_pair_keys=rkeys, keep_self=True,
            )
            qu, qv, qs, _ = load_tsv_edges([FS40 / "foldseek.exhaustive.m8"], pos, 0, 1, col, True, header=None, transform=tf, keep_self=True)
            cfgs = [(cn, None, None, mf_) for cn, mf_ in mfloors]
            run_all_modes(score_name, gu, gv, gs, None, qu, qv, qs, cfgs)
            del gu, gv, gs, qu, qv, qs

    if "dali" in want:
        print("\n=== SCOPe40: DALI (11,137-node own tree) ===", flush=True)
        gu, gv, gs, _ = load_tsv_edges([DL40 / "dali.txt"], pos, 0, 1, 2, True, header=None, keep_self=False)
        qu_all, qv_all, qs_all, _ = load_tsv_edges([DL40 / "dali.txt"], pos, 0, 1, 2, True, header=None, keep_self=True)
        qm = np.isin(qu_all, q3566_idx)
        qu, qv, qs = qu_all[qm], qv_all[qm], qs_all[qm]
        del qu_all, qv_all, qs_all
        run_all_modes("DALI (Z-score)", gu, gv, gs, None, qu, qv, qs,
                      [("1-stage min_obs", None, None, None), ("1-stage miss=0.0", None, None, 0.0)])
        del gu, gv, gs, qu, qv, qs

    if "tmalign" in want:
        print("\n=== SCOPe40: TM-align (11,211-node own tree) ===", flush=True)
        (gu, gv, gs, _), (qu, qv, qs) = load_tsv_edges(
            [DL40 / "TMalign.txt"], pos, 0, 1, 2, True, header=None,
            keep_q_set=q3566_idx, top_k_per_u=200, random_pair_keys=rkeys, keep_self=True,
        )
        run_all_modes("TM-align (TM-score)", gu, gv, gs, None, qu, qv, qs, [("1-stage", None, None, None)])
        del gu, gv, gs, qu, qv, qs

    if "reseek" in want:
        print("\n=== SCOPe40: Reseek 3.01 ===", flush=True)
        res_all = S40DIR / "reseek_all11k.tsv"
        if res_all.exists():
            gu, gv, gs, _ = load_tsv_edges([res_all], pos, 0, 1, 2, True, header=None, transform="neglog10", keep_self=False)
            tag = "Reseek 3.01 all11k (-log10 P)"
        else:
            gu, gv, gs, _ = load_tsv_edges([LOL40 / "reseek_sensitive_fold.tsv"], pos, "query", "target", "pvalue", True, header=0, transform="neglog10", keep_self=False)
            tag = "Reseek 3.01 3.5k-graph (-log10 P)"
        qu, qv, qs, _ = load_tsv_edges([LOL40 / "reseek_sensitive_fold.tsv"], pos, "query", "target", "pvalue", True, header=0, transform="neglog10", keep_self=True)
        run_all_modes(tag, gu, gv, gs, None, qu, qv, qs,
                      [("1-stage min_obs", None, None, None), ("1-stage miss=0.0", None, None, 0.0)])
        del gu, gv, gs, qu, qv, qs

    out_tsv = OUT_DIR / f"{args.out_prefix}.tsv"
    out_json = OUT_DIR / f"{args.out_prefix}.json"
    pd.DataFrame(results).to_csv(out_tsv, sep="\t", index=False, float_format="%.6f")
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {len(results)} rows -> {out_tsv} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
