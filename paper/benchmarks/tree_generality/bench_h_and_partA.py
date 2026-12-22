#!/usr/bin/env python3
"""Competitor + Own-Tree benchmark runner on AF-test-2k (h1_chains),
PDB-test-5k (h2), AF-dom-test-8k (h1_domains), and PDB-2025 (partA).

Calls the compiled standalone Rust implementation of `src/tree.rs` (`tree_rerank.rs`)
and scores every arm with the canonical scorers:
  - H sets: `score_v221.py` (TA vs R2 main, ties=0.5; plus related vs R1 beside on h2)
    on both the full set (in-tree) and the canonical leave-out splits in
    `data/v221_bench/leaveout_tree/<set>/`.
  - Part A (PDB-2025): `independent.py` + `clean.py` (ECOD X-group headline and agreed
    labels), on both full 1,877 domains (in-tree) and stratified 20% leave-out.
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

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(BENCH_DIR / "helpers"))
import apply_tree_and_evalue as AT  # noqa: E402
import curves  # noqa: E402
import score_v221 as SV  # noqa: E402

DATA = ROOT / "data"
P = DATA / "evalue" / "probtest"
OLD_RUNS = DATA / "report_2026-11" / "runs"
V221 = DATA / "v221_bench"
COMP = V221 / "comp"
IC = V221 / "icarus"
LO = V221 / "leaveout_tree"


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


def run_tree_rerank(n, graph_u, graph_v, graph_s, graph_d,
                    q_u, q_v, q_s,
                    mode="joined", heldout_idx=None,
                    k_cand=100, fam_thresh=None, described_min=0.5,
                    floor_override=None, missing_floor=None):
    """Invoke compiled Rust `tree_rerank` via binary packed arrays; returns f64 array aligned with (q_u, q_v, q_s)."""
    bin_path = ensure_tree_rerank_bin()
    with tempfile.TemporaryDirectory(prefix="treererank_") as td:
        td = Path(td)
        g_path = td / "graph.bin"
        q_path = td / "queries.bin"
        o_path = td / "out.bin"

        gdtype = np.dtype([("u", "<u4"), ("v", "<u4"), ("s", "<f8"), ("d", "<f8")])
        g_arr = np.empty(len(graph_u), dtype=gdtype)
        g_arr["u"] = graph_u
        g_arr["v"] = graph_v
        g_arr["s"] = graph_s
        g_arr["d"] = graph_d if graph_d is not None else np.ones(len(graph_u), dtype=np.float64)
        g_arr.tofile(g_path)

        qdtype = np.dtype([("q", "<u4"), ("t", "<u4"), ("s", "<f8")])
        q_arr = np.empty(len(q_u), dtype=qdtype)
        q_arr["q"] = q_u
        q_arr["t"] = q_v
        q_arr["s"] = q_s
        q_arr.tofile(q_path)

        cmd = [
            str(bin_path),
            "--n", str(n),
            "--graph", str(g_path),
            "--queries", str(q_path),
            "--out", str(o_path),
            "--mode", mode,
            "--k", str(k_cand),
            "--described-min", str(described_min),
        ]
        if fam_thresh is not None:
            cmd += ["--fam-thresh", str(fam_thresh)]
        if floor_override is not None:
            cmd += ["--floor", str(floor_override)]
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
        out = np.fromfile(o_path, dtype="<f8")
        assert len(out) == len(q_u)
        return out, meta, proc.stderr.strip()


def load_directed_pairs_fast(path, names, qcol, tcol, vcol, larger,
                             sep="\t", header=None, dcol=None,
                             transform="raw", mirror=False):
    """Stream-load TSV(.gz) into deduplicated directed arrays (qi, ti, val, desc) with larger=better."""
    pos = {q: k for k, q in enumerate(names)}
    n = len(names)
    cache = {}

    def map_col(col):
        for u in pd.unique(col):
            if u not in cache:
                m = SV.norm(str(u), pos)
                cache[u] = pos[m] if m is not None else -1
        return col.map(cache).to_numpy(np.int64)

    usecols = None
    if header == 0:
        want = {qcol, tcol}
        if isinstance(vcol, (tuple, list)):
            want.update(vcol)
        else:
            want.add(vcol)
        if dcol is not None:
            if isinstance(dcol, (tuple, list)):
                want.update(dcol)
            else:
                want.add(dcol)
        usecols = lambda c: c in want or c == "status"  # noqa: E731
    else:
        want = [qcol, tcol]
        if isinstance(vcol, (tuple, list)):
            want.extend(vcol)
        else:
            want.append(vcol)
        usecols = sorted(set(want))

    S = np.full((n, n), -np.inf, dtype=np.float64)
    D = np.full((n, n), np.nan, dtype=np.float64) if dcol is not None else None

    kw = dict(sep=sep, dtype=str, keep_default_na=False, chunksize=4_000_000, usecols=usecols)
    if header is None:
        kw["header"] = None

    for chunk in pd.read_csv(path, **kw):
        if header is None:
            chunk = chunk[chunk[qcol].str.lower() != "query"]
        if "status" in chunk.columns:
            chunk = chunk[chunk["status"].isin(["ok", ""])]
        qi = map_col(chunk[qcol])
        ti = map_col(chunk[tcol])
        valid = (qi >= 0) & (ti >= 0) & (qi != ti)
        if not np.any(valid):
            continue
        qi = qi[valid]
        ti = ti[valid]
        sub = chunk.loc[valid]

        if transform == "raw":
            raw = pd.to_numeric(sub[vcol].replace({"NA": "nan", "": "nan", "-nan": "nan"}), errors="coerce").to_numpy(np.float64)
            raw = np.where(raw <= -1e8, np.nan, raw)
            v = raw if larger else -raw
        elif transform == "neglog10":
            raw = pd.to_numeric(sub[vcol].replace({"NA": "nan", "": "nan"}), errors="coerce").to_numpy(np.float64)
            v = -np.log10(np.maximum(raw, 1e-300))
        elif transform == "lol_logit":
            pr = pd.to_numeric(sub["prob"].replace({"NA": "nan", "": "nan"}), errors="coerce").to_numpy(np.float64)
            ls = pd.to_numeric(sub["lolscore"].replace({"NA": "nan", "": "nan"}), errors="coerce").to_numpy(np.float64)
            pr_c = np.clip(pr, 1e-6, 1.0 - 1e-6)
            v = np.log(pr_c / (1.0 - pr_c)) + 1e-4 * ls
        elif transform == "lol_prob_tb":
            pr = pd.to_numeric(sub["prob"].replace({"NA": "nan", "": "nan"}), errors="coerce").to_numpy(np.float64)
            ls = pd.to_numeric(sub["lolscore"].replace({"NA": "nan", "": "nan"}), errors="coerce").to_numpy(np.float64)
            v = pr + 1e-6 * ls
        elif transform == "min2":
            c1, c2 = vcol
            v1 = pd.to_numeric(sub[c1].replace({"NA": "nan", "": "nan"}), errors="coerce").to_numpy(np.float64)
            v2 = pd.to_numeric(sub[c2].replace({"NA": "nan", "": "nan"}), errors="coerce").to_numpy(np.float64)
            v = np.minimum(v1, v2)
        else:
            raise ValueError(transform)

        ok = np.isfinite(v)
        if not np.any(ok):
            continue
        qi, ti, v = qi[ok], ti[ok], v[ok]
        flat = qi * n + ti
        order = np.argsort(v, kind="mergesort")
        S.flat[flat[order]] = np.maximum(S.flat[flat[order]], v[order])

        if D is not None:
            if isinstance(dcol, (tuple, list)):
                d1 = pd.to_numeric(sub[dcol[0]].replace({"NA": "nan", "": "nan"}), errors="coerce").to_numpy(np.float64)[ok]
                d2 = pd.to_numeric(sub[dcol[1]].replace({"NA": "nan", "": "nan"}), errors="coerce").to_numpy(np.float64)[ok]
                dv = np.minimum(d1, d2)
            else:
                dv = pd.to_numeric(sub[dcol].replace({"NA": "nan", "": "nan"}), errors="coerce").to_numpy(np.float64)[ok]
            dok = np.isfinite(dv)
            if np.any(dok):
                D.flat[flat[dok]] = np.fmax(D.flat[flat[dok]], dv[dok])

    np.fill_diagonal(S, -np.inf)
    if mirror:
        T = S.T.copy()
        fill = np.isneginf(S) & np.isfinite(T)
        S[fill] = T[fill]
        if D is not None:
            DT = D.T.copy()
            dfill = np.isnan(D) & np.isfinite(DT)
            D[dfill] = DT[dfill]

    nz_q, nz_t = np.nonzero(np.isfinite(S))
    vals = S[nz_q, nz_t]
    descs = np.where(np.isfinite(D[nz_q, nz_t]), D[nz_q, nz_t], 0.0) if D is not None else None
    return S, D, nz_q.astype(np.uint32), nz_t.astype(np.uint32), vals.astype(np.float64), descs


def eval_S_on_H(S, T, F, q_rows, t_cols=None):
    R = np.where(np.isfinite(S), -S, np.inf)
    if t_cols is not None:
        Rm = R[np.ix_(q_rows, t_cols)]
        Tm = T[np.ix_(q_rows, t_cols)]
        Fm = F[np.ix_(q_rows, t_cols)]
    else:
        np.fill_diagonal(R, np.inf)
        Rm, Tm, Fm = R[q_rows], T[q_rows], F[q_rows]
    has_rel = Tm.sum(1) > 0
    pq = curves.per_query_first_fp(Rm[has_rel], Tm[has_rel], Fm[has_rel], ties=0.5)
    return float(pq.mean()), int(len(pq)), float("nan"), pq


def trim_graph_from_matrix(S, D, held_idx, k_keep=150):
    n = S.shape[0]
    mask = (1 << 64) - 1
    def sm64_pairs(sz):
        s = 20261112 & mask
        out = []
        seen = set()
        while len(out) < 3000 and sz >= 2:
            s = (s + 0x9e3779b97f4a7c15) & mask
            z = s
            z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & mask
            z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & mask
            a = (z ^ (z >> 31)) % sz
            s = (s + 0x9e3779b97f4a7c15) & mask
            z = s
            z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & mask
            z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & mask
            b = (z ^ (z >> 31)) % sz
            if a == b:
                continue
            if a > b:
                a, b = b, a
            if (a, b) not in seen:
                seen.add((a, b))
                out.append((a, b))
        return out

    gu_list, gv_list = [], []
    for i in range(n):
        row = S[i]
        fin = np.flatnonzero(np.isfinite(row))
        if len(fin) > k_keep:
            top = np.argpartition(-row[fin], k_keep)[:k_keep]
            fin = fin[top]
        if len(fin):
            gu_list.append(np.full(len(fin), i, dtype=np.uint32))
            gv_list.append(fin.astype(np.uint32))
    gu_base = np.concatenate(gu_list)
    gv_base = np.concatenate(gv_list)
    rp_u, rp_v = [], []
    for a, b in sm64_pairs(n):
        rp_u.extend((a, b)); rp_v.extend((b, a))
    if held_idx is not None and len(held_idx) > 0:
        hset = set(int(x) for x in held_idx)
        red = [i for i in range(n) if i not in hset]
        for ia, ib in sm64_pairs(len(red)):
            a, b = red[ia], red[ib]
            rp_u.extend((a, b)); rp_v.extend((b, a))
    all_u = np.concatenate([gu_base, gv_base, np.array(rp_u, dtype=np.uint32)])
    all_v = np.concatenate([gv_base, gu_base, np.array(rp_v, dtype=np.uint32)])
    fin_vals = S[np.isfinite(S)]
    if len(fin_vals) > 0:
        min_v = float(np.min(fin_vals))
        mi, mj = np.nonzero(S == min_v)
        if len(mi) > 0:
            all_u = np.concatenate([all_u, np.array([mi[0]], dtype=np.uint32)])
            all_v = np.concatenate([all_v, np.array([mj[0]], dtype=np.uint32)])
    fin_mask = np.isfinite(S[all_u, all_v])
    all_u, all_v = all_u[fin_mask], all_v[fin_mask]
    keys = all_u.astype(np.uint64) * n + all_v.astype(np.uint64)
    _, uniq = np.unique(keys, return_index=True)
    all_u, all_v = all_u[uniq], all_v[uniq]
    all_s = S[all_u, all_v]
    all_d = np.where(np.isfinite(D[all_u, all_v]), D[all_u, all_v], 0.0) if D is not None else None
    return all_u, all_v, all_s, all_d


def eval_official_ict_H(set_name, names, S_dir, T_main, F_main, T_bes, F_bes, q_all, held_idx, red_idx):
    n = len(names)
    res = {}

    full_t = AT.Tree(AT.load_ict(IC / set_name / "db.ict"))
    S_in = np.full((n, n), -np.inf, dtype=np.float64)
    f_idx = np.array([full_t.idx[nm] for nm in names], dtype=np.int64)
    for q in range(n):
        tv = full_t.joined(int(f_idx[q]))[f_idx]
        s = S_dir[q]
        ok = np.isfinite(s) & np.isfinite(tv)
        S_in[q, ok] = 0.5 * (s[ok] + tv[ok])
    np.fill_diagonal(S_in, -np.inf)
    m_main, nq_main, pr_main, _ = eval_S_on_H(S_in, T_main, F_main, q_all)
    res["full_main"] = m_main
    res["full_pr_auc"] = pr_main
    res["full_nq"] = nq_main
    if T_bes is not None:
        m_bes, _, _, _ = eval_S_on_H(S_in, T_bes, F_bes, q_all)
        res["full_beside"] = m_bes

    red_t = AT.Tree(AT.load_ict(LO / set_name / "reduced.ict"))
    red_names = [names[i] for i in red_idx]
    r_idx = np.array([red_t.idx[nm] for nm in red_names], dtype=np.int64)
    S_lo = np.full((n, n), -np.inf, dtype=np.float64)
    for q in held_idx:
        s = S_dir[q, red_idx]
        ok = np.isfinite(s)
        if not np.any(ok):
            continue
        fill = min(float(np.min(s[ok])), red_t.floor)
        sc = np.full(red_t.n, fill, dtype=np.float64)
        sc[r_idx[ok]] = s[ok]
        _, tv_raw = red_t.place(sc)
        tv = tv_raw[r_idx]
        S_lo[q, red_idx[ok]] = 0.5 * (s[ok] + tv[ok])
    m_lo, nq_lo, _, _ = eval_S_on_H(S_lo, T_main, F_main, held_idx, red_idx)
    res["lo_main"] = m_lo
    res["lo_nq"] = nq_lo
    res["floor_full"] = full_t.floor
    res["floor_red"] = red_t.floor
    return res


def run_h_set(set_name):
    t0 = time.time()
    z = np.load(P / f"labels_{set_name}.npz", allow_pickle=True)
    names = [str(x) for x in z["names"]]
    pos = {nm: i for i, nm in enumerate(names)}
    n = len(names)
    T_main, F_main = z["TA"].copy(), z["R2"].copy()
    T_bes, F_bes = (z["related"].copy(), z["R1"].copy()) if set_name == "h2" else (None, None)
    np.fill_diagonal(T_main, False)
    np.fill_diagonal(F_main, False)
    if T_bes is not None:
        np.fill_diagonal(T_bes, False)
        np.fill_diagonal(F_bes, False)
    q_all = np.arange(n, dtype=np.int64)

    held_names = [l.strip() for l in open(LO / set_name / "heldout.names") if l.strip()]
    held_set = set(held_names)
    held_idx = np.array([pos[nm] for nm in held_names], dtype=np.int64)
    red_idx = np.array([i for i, nm in enumerate(names) if nm not in held_set], dtype=np.int64)

    print(f"\n==================== {set_name} (n={n}, heldout={len(held_idx)}, red={len(red_idx)}) ====================", flush=True)

    C = P / "comp" / set_name
    K = OLD_RUNS / "comp" / set_name
    I = IC / set_name
    FC = COMP / set_name
    h1 = set_name.startswith("h1")

    lol_path = (FC / "lolalign.tsv.gz") if h1 else (K / "lolalign.tsv.gz")
    fs_def_path = (FC / "foldseek.default.m8.gz") if h1 else (C / "foldseek.default.m8")
    fs_exh_path = (FC / "foldseek.exhaustive.m8.gz") if h1 else (C / "foldseek.exhaustive.m8")
    res_path = (C / "masked" / "reseek.sensitive.fold.tsv") if h1 else (C / "reseek.sensitive.fold.tsv")

    results = []

    def evaluate_method(label, S_dir, D_mat, qu, qv, qs, qd, configs, also_official_ict=False):
        b_main, nq_main, b_pr, _ = eval_S_on_H(S_dir, T_main, F_main, q_all)
        b_bes = eval_S_on_H(S_dir, T_bes, F_bes, q_all)[0] if T_bes is not None else None
        b_lo, nq_lo, _, _ = eval_S_on_H(S_dir, T_main, F_main, held_idx, red_idx)

        if also_official_ict:
            off = eval_official_ict_H(set_name, names, S_dir, T_main, F_main, T_bes, F_bes, q_all, held_idx, red_idx)
            rec = {
                "dataset": set_name, "method": f"{label} [official .ict]",
                "base_main": b_main, "tree_main": off["full_main"], "delta_main": off["full_main"] - b_main,
                "base_beside": b_bes, "tree_beside": off.get("full_beside"),
                "lo_base": b_lo, "lo_tree": off["lo_main"], "lo_delta": off["lo_main"] - b_lo,
                "nq_full": nq_main, "nq_lo": nq_lo, "floor": off["floor_full"],
                "base_pr_auc": b_pr, "tree_pr_auc": off["full_pr_auc"],
            }
            results.append(rec)
            bes_s = f" | R1 {b_bes:.4f}->{off['full_beside']:.4f}" if b_bes is not None else ""
            print(f"  {rec['method']:44s} | {b_main:.4f} -> {off['full_main']:.4f} ({off['full_main']-b_main:+.4f}){bes_s} | LO {b_lo:.4f} -> {off['lo_main']:.4f} ({off['lo_main']-b_lo:+.4f}) | fl={off['floor_full']:.3f}", flush=True)

        held_mask = np.zeros(n, dtype=bool)
        held_mask[held_idx] = True
        lo_row_mask = held_mask[qu] & (~held_mask[qv])
        lo_qu, lo_qv, lo_qs = qu[lo_row_mask], qv[lo_row_mask], qs[lo_row_mask]

        if len(qu) > 4_000_000:
            tu, tv, ts, td = trim_graph_from_matrix(S_dir, D_mat, held_idx, k_keep=200)
        else:
            tu, tv, ts, td = qu, qv, qs, qd

        for cfg_name, fth, use_desc, mfloor in configs:
            if fth is None or len(qu) > 35_000_000:
                gu_, gv_, gs_, gd_ = tu, tv, ts, (td if use_desc else None)
            else:
                gu_, gv_, gs_, gd_ = qu, qv, qs, (qd if use_desc else None)
            out_in, meta_in, _ = run_tree_rerank(
                n, gu_, gv_, gs_, gd_, qu, qv, qs,
                mode="joined", fam_thresh=fth, missing_floor=mfloor,
            )
            S_in = np.full((n, n), -np.inf, dtype=np.float64)
            S_in[qu, qv] = out_in
            np.fill_diagonal(S_in, -np.inf)
            t_main, _, t_pr, _ = eval_S_on_H(S_in, T_main, F_main, q_all)
            t_bes = eval_S_on_H(S_in, T_bes, F_bes, q_all)[0] if T_bes is not None else None

            out_lo, _, _ = run_tree_rerank(
                n, gu_, gv_, gs_, gd_, lo_qu, lo_qv, lo_qs,
                mode="leaveout", heldout_idx=held_idx, fam_thresh=fth, missing_floor=mfloor,
            )
            S_lo = np.full((n, n), -np.inf, dtype=np.float64)
            S_lo[lo_qu, lo_qv] = out_lo
            t_lo, _, _, _ = eval_S_on_H(S_lo, T_main, F_main, held_idx, red_idx)

            fl = float(meta_in.get("floor", "nan"))
            rec = {
                "dataset": set_name, "method": f"{label} [{cfg_name}]",
                "base_main": b_main, "tree_main": t_main, "delta_main": t_main - b_main,
                "base_beside": b_bes, "tree_beside": t_bes,
                "lo_base": b_lo, "lo_tree": t_lo, "lo_delta": t_lo - b_lo,
                "nq_full": nq_main, "nq_lo": nq_lo, "floor": fl,
                "base_pr_auc": b_pr, "tree_pr_auc": t_pr,
            }
            results.append(rec)
            bes_s = f" | R1 {b_bes:.4f}->{t_bes:.4f}" if b_bes is not None else ""
            print(f"  {rec['method']:44s} | {b_main:.4f} -> {t_main:.4f} ({t_main-b_main:+.4f}){bes_s} | LO {b_lo:.4f} -> {t_lo:.4f} ({t_lo-b_lo:+.4f}) | fl={fl:.3f}", flush=True)

    S, D, qu, qv, qs, qd = load_directed_pairs_fast(
        I / "exhaustive.tsv", names, "query", "target", "prob_logodds", True,
        header=0, dcol="tm_rigid_max", mirror=True,
    )
    evaluate_method(
        "ICARUS2 (exhaustive)", S, D, qu, qv, qs, qd,
        [("2-stage fam=8", 8.0, True, None), ("1-stage", None, False, None)],
        also_official_ict=True,
    )
    del S, D, qu, qv, qs, qd

    if (I / "default.tsv").exists():
        S, D, qu, qv, qs, qd = load_directed_pairs_fast(
            I / "default.tsv", names, "query", "target", "prob_logodds", True,
            header=0, dcol="tm_rigid_max", mirror=False,
        )
        evaluate_method(
            "ICARUS2 (default, sparse)", S, D, qu, qv, qs, qd,
            [("2-stage fam=8", 8.0, True, None), ("1-stage", None, False, None)],
            also_official_ict=True,
        )
        del S, D, qu, qv, qs, qd

    S, D, qu, qv, qs, qd = load_directed_pairs_fast(
        lol_path, names, "query", "target", "lolscore", True,
        header=0, dcol=("qtmscore", "ttmscore"), mirror=False,
    )
    cfgs_lol = [("1-stage min_obs", None, False, None)]
    if h1:
        cfgs_lol.append(("1-stage miss=0.0", None, False, 0.0))
    elif set_name == "h2":
        cfgs_lol.extend([("2-stage fam=0.65", 0.65, True, None), ("2-stage fam=0.55", 0.55, True, None)])
    evaluate_method("LoL-align (lolscore)", S, D, qu, qv, qs, qd, cfgs_lol)
    del S, D, qu, qv, qs, qd

    S, D, qu, qv, qs, qd = load_directed_pairs_fast(
        lol_path, names, "query", "target", ("prob", "lolscore"), True,
        header=0, dcol=("qtmscore", "ttmscore"), transform="lol_logit", mirror=False,
    )
    cfgs_lolp = [("1-stage min_obs", None, False, None), ("2-stage fam=8", 8.0, True, None)]
    if h1:
        cfgs_lolp.append(("1-stage miss=-13.8", None, False, math.log(1e-6 / (1.0 - 1e-6))))
    evaluate_method("LoL-align (logit prob)", S, D, qu, qv, qs, qd, cfgs_lolp)
    del S, D, qu, qv, qs, qd

    S, D, qu, qv, qs, _ = load_directed_pairs_fast(
        fs_exh_path, names, 0, 1, 10, True, header=None, transform="neglog10", mirror=False,
    )
    evaluate_method("Foldseek exh (-log10 E)", S, D, qu, qv, qs, None, [("1-stage", None, False, None)])
    del S, D, qu, qv, qs

    S, D, qu, qv, qs, _ = load_directed_pairs_fast(
        fs_exh_path, names, 0, 1, 11, True, header=None, transform="raw", mirror=False,
    )
    fsb_cfgs = [("1-stage", None, False, None)]
    if set_name == "h2":
        fsb_cfgs.append(("2-stage fam=250", 250.0, False, None))
    evaluate_method("Foldseek exh (bits)", S, D, qu, qv, qs, None, fsb_cfgs)
    del S, D, qu, qv, qs

    S, D, qu, qv, qs, _ = load_directed_pairs_fast(
        fs_def_path, names, 0, 1, 10, True, header=None, transform="neglog10", mirror=False,
    )
    evaluate_method(
        "Foldseek def (-log10 E)", S, D, qu, qv, qs, None,
        [("1-stage min_obs", None, False, None), ("1-stage miss=-1.0", None, False, -1.0)],
    )
    del S, D, qu, qv, qs

    S, D, qu, qv, qs, _ = load_directed_pairs_fast(
        fs_def_path, names, 0, 1, 11, True, header=None, transform="raw", mirror=False,
    )
    evaluate_method(
        "Foldseek def (bits)", S, D, qu, qv, qs, None,
        [("1-stage min_obs", None, False, None), ("1-stage miss=0.0", None, False, 0.0)],
    )
    del S, D, qu, qv, qs

    S, D, qu, qv, qs, _ = load_directed_pairs_fast(
        res_path, names, 0, 1, 2, True, header=None, transform="neglog10", mirror=False,
    )
    evaluate_method(
        "Reseek (-log10 P)", S, D, qu, qv, qs, None,
        [("1-stage min_obs", None, False, None), ("1-stage miss=0.0", None, False, 0.0)],
    )
    del S, D, qu, qv, qs

    print(f"Finished {set_name} in {time.time()-t0:.1f}s", flush=True)
    return results


def run_partA():
    t0 = time.time()
    EV = DATA / "lolalign" / "he_code" / "research" / "evalue"
    sys.path.insert(0, str(EV))
    sys.path.insert(0, str(EV / "explore"))
    import clean as CL  # noqa: E402
    import independent as I  # noqa: E402
    import structures as ST  # noqa: E402

    names_all, lab, _, false, true = I.truth("A")
    new_set = {l.strip() for l in open(I.OUT / "A" / "new_domains.txt") if l.strip()}
    keep = np.array([q in new_set for q in names_all], dtype=bool)
    newnames = [q for q in names_all if q in new_set]
    n = len(newnames)
    pos = {nm: i for i, nm in enumerate(newnames)}
    sel = np.ix_(keep, keep)

    T_head = true[sel].copy()
    F_head = false["X"][sel].copy()
    np.fill_diagonal(T_head, False)
    np.fill_diagonal(F_head, False)

    structs, seq = ST.structures()
    st = [structs[q] for q in newnames]
    dis = CL.disagree(st)
    T_agr = (T_head & ~dis).copy()
    F_agr = (CL.agreed_unrelated(st, seq) & F_head).copy()
    np.fill_diagonal(T_agr, False)
    np.fill_diagonal(F_agr, False)

    # Stratified 20% leave-out mask (seed 42 by ECOD X-group)
    x_new = np.array([lab[q]["x_group"] for q in newnames])
    rng = np.random.default_rng(42)
    q_mask = np.zeros(n, dtype=bool)
    by_x = {}
    for i, xg in enumerate(x_new):
        by_x.setdefault(xg, []).append(i)
    for xg, members in sorted(by_x.items()):
        if len(members) >= 2:
            k_hold = max(1, int(round(0.20 * len(members))))
            if k_hold >= len(members):
                k_hold = len(members) - 1
            for chosen in rng.choice(members, size=k_hold, replace=False):
                q_mask[chosen] = True
    held_idx = np.flatnonzero(q_mask)
    red_idx = np.flatnonzero(~q_mask)
    q_all = np.arange(n, dtype=np.int64)

    print(f"\n==================== partA / PDB-2025 (n={n}, heldout={len(held_idx)}, red={len(red_idx)}) ====================", flush=True)

    NEW = DATA / "lolalign" / "partA"
    IND_A = DATA / "evalue" / "independent" / "A"
    IC_ROWS = DATA / "v221_rerun" / "search_older" / "out" / "partA.tsv"
    if not IC_ROWS.exists():
        IC_ROWS = DATA / "report_2026-11" / "runs" / "v2100" / "out" / "partA.tsv"
    ICT_A = DATA / "v221_rerun" / "search_older" / "tree_v221" / "partA" / "db.ict"

    results = []

    def eval_partA_mat(S, T, F, qr, tc=None):
        R = np.where(np.isfinite(S), -S, np.inf)
        if tc is None:
            np.fill_diagonal(R, np.inf)
            Rm, Tm, Fm = R[qr], T[qr], F[qr]
        else:
            Rm, Tm, Fm = R[np.ix_(qr, tc)], T[np.ix_(qr, tc)], F[np.ix_(qr, tc)]
        has = Tm.sum(1) > 0
        s_ = curves.per_query_first_fp(Rm[has], Tm[has], Fm[has], ties=0.5)
        return float(np.nanmean(s_)), int(has.sum())

    def evaluate_A(label, S_dir, qu, qv, qs, qd, configs, also_official_ict=False):
        b_h, nq_h = eval_partA_mat(S_dir, T_head, F_head, q_all)
        b_a, _ = eval_partA_mat(S_dir, T_agr, F_agr, q_all)
        b_lo, nq_lo = eval_partA_mat(S_dir, T_head, F_head, held_idx, red_idx)
        b_lo_a, _ = eval_partA_mat(S_dir, T_agr, F_agr, held_idx, red_idx)

        lo_row_mask = q_mask[qu] & (~q_mask[qv])
        lo_qu, lo_qv, lo_qs = qu[lo_row_mask], qv[lo_row_mask], qs[lo_row_mask]

        if also_official_ict:
            t_off = AT.Tree(AT.load_ict(ICT_A))
            f_idx = np.array([t_off.idx[nm] for nm in newnames], dtype=np.int64)
            S_in = np.full((n, n), -np.inf, dtype=np.float64)
            for q in range(n):
                tv = t_off.joined(int(f_idx[q]))[f_idx]
                s = S_dir[q]
                ok = np.isfinite(s) & np.isfinite(tv)
                S_in[q, ok] = 0.5 * (s[ok] + tv[ok])
            np.fill_diagonal(S_in, -np.inf)
            t_h, _ = eval_partA_mat(S_in, T_head, F_head, q_all)
            t_a, _ = eval_partA_mat(S_in, T_agr, F_agr, q_all)
            out_lo, _, _ = run_tree_rerank(n, qu, qv, qs, qd, lo_qu, lo_qv, lo_qs, mode="leaveout", heldout_idx=held_idx, fam_thresh=8.0)
            S_lo = np.full((n, n), -np.inf, dtype=np.float64)
            S_lo[lo_qu, lo_qv] = out_lo
            t_lo_off, _ = eval_partA_mat(S_lo, T_head, F_head, held_idx, red_idx)
            t_lo_a_off, _ = eval_partA_mat(S_lo, T_agr, F_agr, held_idx, red_idx)
            rec = {
                "dataset": "partA", "method": f"{label} [official db.ict]",
                "base_main": b_h, "tree_main": t_h, "delta_main": t_h - b_h,
                "base_beside": b_a, "tree_beside": t_a,
                "lo_base": b_lo, "lo_tree": t_lo_off, "lo_delta": t_lo_off - b_lo,
                "nq_full": nq_h, "nq_lo": nq_lo, "floor": t_off.floor,
                "lo_base_agr": b_lo_a, "lo_tree_agr": t_lo_a_off,
            }
            results.append(rec)
            print(f"  {rec['method']:44s} | X {b_h:.4f}->{t_h:.4f} ({t_h-b_h:+.4f}) | Agr {b_a:.4f}->{t_a:.4f} ({t_a-b_a:+.4f}) | fl={t_off.floor:.3f}", flush=True)

        for cfg_name, fth, d_arr, mfloor in configs:
            out_in, meta_in, _ = run_tree_rerank(
                n, qu, qv, qs, d_arr, qu, qv, qs,
                mode="joined", fam_thresh=fth, missing_floor=mfloor,
            )
            S_in = np.full((n, n), -np.inf, dtype=np.float64)
            S_in[qu, qv] = out_in
            np.fill_diagonal(S_in, -np.inf)
            t_h, _ = eval_partA_mat(S_in, T_head, F_head, q_all)
            t_a, _ = eval_partA_mat(S_in, T_agr, F_agr, q_all)

            out_lo, _, _ = run_tree_rerank(
                n, qu, qv, qs, d_arr, lo_qu, lo_qv, lo_qs,
                mode="leaveout", heldout_idx=held_idx, fam_thresh=fth, missing_floor=mfloor,
            )
            S_lo = np.full((n, n), -np.inf, dtype=np.float64)
            S_lo[lo_qu, lo_qv] = out_lo
            t_lo, _ = eval_partA_mat(S_lo, T_head, F_head, held_idx, red_idx)
            t_lo_a, _ = eval_partA_mat(S_lo, T_agr, F_agr, held_idx, red_idx)

            fl = float(meta_in.get("floor", "nan"))
            rec = {
                "dataset": "partA", "method": f"{label} [{cfg_name}]",
                "base_main": b_h, "tree_main": t_h, "delta_main": t_h - b_h,
                "base_beside": b_a, "tree_beside": t_a,
                "lo_base": b_lo, "lo_tree": t_lo, "lo_delta": t_lo - b_lo,
                "nq_full": nq_h, "nq_lo": nq_lo, "floor": fl,
                "lo_base_agr": b_lo_a, "lo_tree_agr": t_lo_a,
            }
            results.append(rec)
            print(f"  {rec['method']:44s} | X {b_h:.4f}->{t_h:.4f} ({t_h-b_h:+.4f}) | Agr {b_a:.4f}->{t_a:.4f} ({t_a-b_a:+.4f}) | LO-X {b_lo:.4f}->{t_lo:.4f} ({t_lo-b_lo:+.4f}) | fl={fl:.3f}", flush=True)

    S, _, qu, qv, qs, qd = load_directed_pairs_fast(
        IC_ROWS, newnames, "query", "target", "prob_logodds", True,
        header=0, dcol="tm_rigid_max", mirror=True,
    )
    evaluate_A("ICARUS2", S, qu, qv, qs, qd, [("2-stage fam=8", 8.0, qd, None), ("1-stage", None, None, None)], also_official_ict=True)

    S, _, qu, qv, qs, qd = load_directed_pairs_fast(
        NEW / "lolalign.tsv", newnames, "query", "target", "lolscore", True,
        header=0, dcol=("qtmscore", "ttmscore"), mirror=False,
    )
    evaluate_A("LoL-align (lolscore)", S, qu, qv, qs, qd, [("1-stage", None, None, None)])

    S, _, qu, qv, qs, qd = load_directed_pairs_fast(
        NEW / "lolalign.tsv", newnames, "query", "target", ("prob", "lolscore"), True,
        header=0, dcol=("qtmscore", "ttmscore"), transform="lol_logit", mirror=False,
    )
    evaluate_A("LoL-align (logit prob)", S, qu, qv, qs, qd, [("1-stage", None, None, None), ("2-stage fam=8", 8.0, qd, None)])

    S, _, qu, qv, qs, _ = load_directed_pairs_fast(
        IND_A / "foldseek.exhaustive.m8", newnames, 0, 1, 10, True, header=None, transform="neglog10",
    )
    evaluate_A("Foldseek exh (-log10 E)", S, qu, qv, qs, None, [("1-stage", None, None, None)])

    S, _, qu, qv, qs, _ = load_directed_pairs_fast(
        IND_A / "foldseek.exhaustive.m8", newnames, 0, 1, 11, True, header=None, transform="raw",
    )
    evaluate_A("Foldseek exh (bits)", S, qu, qv, qs, None, [("1-stage", None, None, None)])

    S, _, qu, qv, qs, _ = load_directed_pairs_fast(
        IND_A / "foldseek.default.m8", newnames, 0, 1, 10, True, header=None, transform="neglog10",
    )
    evaluate_A("Foldseek def (-log10 E)", S, qu, qv, qs, None, [("1-stage min_obs", None, None, None), ("1-stage miss=-1.0", None, None, -1.0)])

    S, _, qu, qv, qs, _ = load_directed_pairs_fast(
        IND_A / "foldseek.default.m8", newnames, 0, 1, 11, True, header=None, transform="raw",
    )
    evaluate_A("Foldseek def (bits)", S, qu, qv, qs, None, [("1-stage min_obs", None, None, None), ("1-stage miss=0.0", None, None, 0.0)])

    S, _, qu, qv, qs, _ = load_directed_pairs_fast(
        IND_A / "dali" / "dali.tsv", newnames, "query", "target", "z_score", True, header=0, mirror=True,
    )
    evaluate_A("DALI (Z-score)", S, qu, qv, qs, None, [("1-stage min_obs", None, None, None), ("1-stage miss=0.0", None, None, 0.0)])

    S_tm = np.full((n, n), -np.inf, dtype=np.float64)
    tm_dir = IND_A / "tmalign"
    for qi, qname in enumerate(newnames):
        p = tm_dir / f"{qname}.tsv"
        if not p.exists():
            continue
        with open(p) as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                x = line.rstrip("\n").split("\t")
                if len(x) < 4:
                    continue
                tn = SV.norm(x[1], pos)
                if tn is None:
                    continue
                ti = pos[tn]
                if ti != qi:
                    v = min(float(x[2]), float(x[3]))
                    if v > S_tm[qi, ti]:
                        S_tm[qi, ti] = v
    np.fill_diagonal(S_tm, -np.inf)
    nz_q, nz_t = np.nonzero(np.isfinite(S_tm))
    evaluate_A("TM-align (min TM)", S_tm, nz_q.astype(np.uint32), nz_t.astype(np.uint32), S_tm[nz_q, nz_t], None, [("1-stage", None, None, None)])

    S_kp = np.full((n, n), -np.inf, dtype=np.float64)
    for ch in pd.read_csv(NEW / "kpax.tsv", sep="\t", dtype=str, keep_default_na=False, chunksize=2_000_000):
        ch = ch[ch["P"].str.lstrip("-") != "nan"]
        qi = ch["query"].map(lambda s: pos.get(SV.norm(s, pos), -1)).to_numpy(np.int64)
        ti = ch["target"].map(lambda s: pos.get(SV.norm(s, pos), -1)).to_numpy(np.int64)
        v = pd.to_numeric(ch["G-Score"], errors="coerce").to_numpy(np.float64)
        ok = (qi >= 0) & (ti >= 0) & (qi != ti) & np.isfinite(v)
        qi, ti, v = qi[ok], ti[ok], v[ok]
        flat = qi * n + ti
        o = np.argsort(v, kind="mergesort")
        S_kp.flat[flat[o]] = np.maximum(S_kp.flat[flat[o]], v[o])
    np.fill_diagonal(S_kp, -np.inf)
    nz_q, nz_t = np.nonzero(np.isfinite(S_kp))
    evaluate_A("KPAX (G-score)", S_kp, nz_q.astype(np.uint32), nz_t.astype(np.uint32), S_kp[nz_q, nz_t], None, [("1-stage min_obs", None, None, None), ("1-stage miss=0.0", None, None, 0.0)])

    S, _, qu, qv, qs, _ = load_directed_pairs_fast(
        NEW / "usalign_mm7.tsv", newnames, "query", "target", ("TM1", "TM2"), True, header=0, transform="min2", mirror=True,
    )
    evaluate_A("US-align -mm 7 (min TM)", S, qu, qv, qs, None, [("1-stage", None, None, None)])

    S, _, qu, qv, qs, _ = load_directed_pairs_fast(
        IND_A / "reseek.sensitive.fold.tsv", newnames, 0, 1, 2, True, header=None, transform="neglog10",
    )
    evaluate_A("Reseek (-log10 P)", S, qu, qv, qs, None, [("1-stage min_obs", None, None, None), ("1-stage miss=0.0", None, None, 0.0)])

    print(f"Finished partA in {time.time()-t0:.1f}s", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+", choices=["h1_chains", "h2", "h1_domains", "partA", "all"])
    ap.add_argument("--out-prefix", default="results_h_partA")
    args = ap.parse_args()
    targets = ["h1_chains", "partA", "h2", "h1_domains"] if "all" in args.sets else args.sets

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_res = []
    for s in targets:
        if s == "partA":
            all_res.extend(run_partA())
        else:
            all_res.extend(run_h_set(s))

    df = pd.DataFrame(all_res)
    out_tsv = OUT_DIR / f"{args.out_prefix}.tsv"
    out_json = OUT_DIR / f"{args.out_prefix}.json"
    df.to_csv(out_tsv, sep="\t", index=False, float_format="%.6f")
    out_json.write_text(json.dumps(all_res, indent=2) + "\n")
    print(f"\nSaved {len(all_res)} rows -> {out_tsv}")


if __name__ == "__main__":
    main()
