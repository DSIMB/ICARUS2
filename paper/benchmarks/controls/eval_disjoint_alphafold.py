#!/usr/bin/env python3
"""Strictly disjoint AlphaFold test-subset control evaluation (AF-test-2k & AF-dom-test-8k;
Supplementary Table 4, Controls 1a-1c).

Checks exact UniProt accession overlap between the unlabelled 100,000-model Swiss-Prot
tuning pool (`data/precluster/step8/runs/dev_db_names.txt`) + 200 tuning queries
(`data/precluster/step8/runs/dev_q_names.txt`) and the two AlphaFold test sets
(`h1_chains` = AF-test-2k; `h1_domains` = AF-dom-test-8k), then evaluates all v2.21.0
search methods using the canonical `score_v221.py` / `curves.py` scoring protocol
(ties=0.5, SEED=20261102, DRAWS=2000, query & fold-group bootstraps) across:
  - full                 : full benchmark
  - disjoint_pool_q      : queries outside 100k pool, searched against full target DB
  - disjoint_all_q       : queries outside (100k pool U 200 tuning queries), full target DB
  - disjoint_pool_qt     : queries & targets both outside 100k pool
  - disjoint_all_qt      : queries & targets both outside (100k pool U 200 tuning queries)
  - overlap_pool_q       : queries inside 100k pool, searched against full target DB
  - overlap_all_q        : queries inside (100k pool U 200 tuning queries), full target DB
"""
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

HERE = Path(__file__).resolve().parent
BENCH_DIR = HERE.parent
ROOT = Path(os.environ.get("ICARUS_BENCHMARK_ROOT", HERE.parents[2]))
OUT_DIR = Path(os.environ.get("ICARUS_CONTROLS_OUT", ROOT / "data" / "v221_bench" / "controls"))

sys.path.insert(0, str(BENCH_DIR / "helpers"))
sys.path.insert(0, str(BENCH_DIR))

import score_v221 as sv  # noqa: E402

SEED = sv.SEED      # 20261102
DRAWS = sv.DRAWS    # 2000


def uniprot_of(name: str) -> str:
    m = re.match(r"^AF-([A-Z0-9]+)-F\d+", name)
    if m:
        return m.group(1)
    return name.split("_")[0]


def boot_mean_qg(vals: np.ndarray, groups: np.ndarray, seed: int = SEED):
    """Return [mean, q_lo, q_hi, g_lo, g_hi] using 2,000 percentile bootstrap draws."""
    n = len(vals)
    if n == 0:
        return [None, None, None, None, None]
    rng = np.random.default_rng(seed)
    q = vals[rng.integers(0, n, size=(DRAWS, n))].mean(axis=1)
    ug, inv = np.unique(groups, return_inverse=True)
    G = len(ug)
    g_sum = np.bincount(inv, weights=vals, minlength=G)
    g_cnt = np.bincount(inv, minlength=G).astype(np.float64)
    picks = rng.integers(0, G, size=(DRAWS, G))
    gm = g_sum[picks].sum(axis=1) / g_cnt[picks].sum(axis=1)
    return [
        float(vals.mean()),
        float(np.percentile(q, 2.5)),
        float(np.percentile(q, 97.5)),
        float(np.percentile(gm, 2.5)),
        float(np.percentile(gm, 97.5)),
    ]


def boot_paired_fast(diff: np.ndarray, groups: np.ndarray, rng):
    """Algebraic equivalent of score_v221.boot_paired (identical RNG draws)."""
    n = len(diff)
    if n == 0:
        return [0.0, 0.0, 0.0, 0.0]
    q = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(DRAWS)])
    ug, inv = np.unique(groups, return_inverse=True)
    G = len(ug)
    g_sum = np.bincount(inv, weights=diff, minlength=G)
    g_cnt = np.bincount(inv, minlength=G).astype(np.float64)
    gm = np.empty(DRAWS, dtype=np.float64)
    for i in range(DRAWS):
        pick = rng.integers(0, G, G)
        gm[i] = g_sum[pick].sum() / g_cnt[pick].sum()
    return [
        float(np.percentile(q, 2.5)),
        float(np.percentile(q, 97.5)),
        float(np.percentile(gm, 2.5)),
        float(np.percentile(gm, 97.5)),
    ]


def two_sample_boot_diff(a: np.ndarray, b: np.ndarray, seed: int = SEED):
    """Bootstrap 95% CI and Mann-Whitney U P-value for mean(a) - mean(b)."""
    rng = np.random.default_rng(seed)
    na, nb = len(a), len(b)
    diffs = np.array([
        a[rng.integers(0, na, na)].mean() - b[rng.integers(0, nb, nb)].mean()
        for _ in range(DRAWS)
    ])
    mwu = mannwhitneyu(a, b, alternative="two-sided")
    return {
        "n_a": int(na),
        "n_b": int(nb),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff": float(a.mean() - b.mean()),
        "ci_lo": float(np.percentile(diffs, 2.5)),
        "ci_hi": float(np.percentile(diffs, 97.5)),
        "mwu_p": float(mwu.pvalue),
    }


def main():
    t0 = time.time()
    step8 = ROOT / "data" / "precluster" / "step8" / "runs"
    dev_db = [l.strip() for l in open(step8 / "dev_db_names.txt") if l.strip()]
    dev_q = [l.strip() for l in open(step8 / "dev_q_names.txt") if l.strip()]
    dev_db_acc = {uniprot_of(x) for x in dev_db}
    dev_q_acc = {uniprot_of(x) for x in dev_q}

    assert len(dev_db) == 100_000 and len(dev_db_acc) == 100_000
    assert len(dev_q) == 200 and len(dev_q_acc) == 200
    assert len(dev_db_acc & dev_q_acc) == 0

    summary = {
        "tuning_pool": {
            "dev_db_models": len(dev_db),
            "dev_q_queries": len(dev_q),
            "dev_db_dev_q_intersection": len(dev_db_acc & dev_q_acc),
        },
        "datasets": {},
    }

    metric_rows = []
    paired_rows = []

    for set_name, paper_name in [("h1_chains", "AF-test-2k"), ("h1_domains", "AF-dom-test-8k")]:
        ts = time.time()
        print(f"\n=== Processing {set_name} ({paper_name}) ===", flush=True)
        z = np.load(sv.P / f"labels_{set_name}.npz", allow_pickle=True)
        names = [str(x) for x in z["names"]]
        n = len(names)
        keys = json.loads(str(z["keys"]))
        group = np.array([k[0] if k else "none" for k in keys])
        readings = {"main": (z["TA"].copy(), z["R2"].copy()), "beside": (z["related"].copy(), z["R1"].copy())}
        for T, F in readings.values():
            np.fill_diagonal(T, False)
            np.fill_diagonal(F, False)

        accs = [uniprot_of(x) for x in names]
        in_db = np.array([a in dev_db_acc for a in accs], bool)
        in_q = np.array([a in dev_q_acc for a in accs], bool)
        in_all = in_db | in_q
        all_true = np.ones(n, bool)

        q_overlap_names = [names[i] for i in np.flatnonzero(in_q)]
        q_overlap_accs = sorted({accs[i] for i in np.flatnonzero(in_q)})
        db_overlap_accs = sorted({accs[i] for i in np.flatnonzero(in_db)})
        T_main = readings["main"][0]
        has_rel_full = T_main.sum(1) > 0

        overlap_info = {
            "total_entries": n,
            "unique_uniprot_accs": len(set(accs)),
            "in_100k_pool_entries": int(in_db.sum()),
            "in_100k_pool_unique_accs": len(db_overlap_accs),
            "in_200_tuning_q_entries": int(in_q.sum()),
            "in_200_tuning_q_unique_accs": len(q_overlap_accs),
            "in_200_tuning_q_names": q_overlap_names,
            "in_200_tuning_q_accs": q_overlap_accs,
            "in_both_db_and_q_entries": int((in_db & in_q).sum()),
            "in_either_entries": int(in_all.sum()),
            "disjoint_of_100k_pool_entries": int((~in_db).sum()),
            "strictly_disjoint_of_pool_and_tuning_q_entries": int((~in_all).sum()),
            "queries_with_rel_full_main": int(has_rel_full.sum()),
            "queries_with_rel_disjoint_pool_q_main": int((has_rel_full & (~in_db)).sum()),
            "queries_with_rel_disjoint_all_q_main": int((has_rel_full & (~in_all)).sum()),
            "queries_with_rel_overlap_pool_q_main": int((has_rel_full & in_db).sum()),
            "queries_with_rel_overlap_all_q_main": int((has_rel_full & in_all).sum()),
        }

        ref_json = json.load(open(sv.EVAL / f"{set_name}.json"))
        ref_npz = np.load(sv.EVAL / f"{set_name}_perquery.npz")

        slices = [
            ("full", all_true, all_true),
            ("disjoint_pool_q", ~in_db, all_true),
            ("disjoint_all_q", ~in_all, all_true),
            ("disjoint_pool_qt", ~in_db, ~in_db),
            ("disjoint_all_qt", ~in_all, ~in_all),
            ("overlap_pool_q", in_db, all_true),
            ("overlap_all_q", in_all, all_true),
        ]

        per_slice = {}
        slice_meta = {}
        ds_out = {"paper_name": paper_name, "overlap": overlap_info, "slices": {}, "verification": {}}

        for sname, qm, tm in slices:
            slice_meta[sname] = {"n_q_pool": int(qm.sum()), "n_t_pool": int(tm.sum())}
            ds_out["slices"][sname] = {
                "n_q_pool": int(qm.sum()),
                "n_t_pool": int(tm.sum()),
                "readings": {},
            }

        max_ref_diff = 0.0
        for label, reader in sv.programs_h(set_name):
            R, _ = reader(names)
            for sname, qm, tm in slices:
                q_idx = np.flatnonzero(qm)
                t_idx = np.flatnonzero(tm)
                for rd, (T, F) in readings.items():
                    pq, mask, m = sv.evaluate_matrix(R, T, F, q_idx, t_idx)
                    active_rows = q_idx[mask]
                    grp_active = group[active_rows]
                    mean_val, q_lo, q_hi, g_lo, g_hi = boot_mean_qg(pq, grp_active, seed=SEED)
                    m_ext = {
                        "queries": m["queries"],
                        "n_fold_groups": int(len(np.unique(grp_active))),
                        "mean": mean_val,
                        "q_ci_lo": q_lo,
                        "q_ci_hi": q_hi,
                        "g_ci_lo": g_lo,
                        "g_ci_hi": g_hi,
                        "pr_auc": m["pr_auc"],
                        "found_0.1": m["found_at"].get("0.1"),
                        "found_1.0": m["found_at"].get("1.0"),
                        "found_10.0": m["found_at"].get("10.0"),
                    }
                    ds_out["slices"][sname]["readings"].setdefault(rd, {})[label] = m_ext
                    per_slice[(sname, rd, label)] = (pq, active_rows)

                    if sname == "full":
                        ref_m = ref_json["readings"][rd]["all queries"][label]["mean"]
                        diff = abs(mean_val - ref_m)
                        max_ref_diff = max(max_ref_diff, diff)
                        assert diff < 1e-12, f"Mismatch vs ref JSON on {set_name} {rd} {label}: {mean_val} vs {ref_m}"
                        ref_pq = ref_npz[f"{rd}|all|{label}"]
                        assert np.allclose(pq, ref_pq, atol=1e-12), f"Mismatch vs ref NPZ on {set_name} {rd} {label}"

                    metric_rows.append({
                        "dataset": paper_name,
                        "set_id": set_name,
                        "reading": rd,
                        "slice": sname,
                        "n_q_pool": slice_meta[sname]["n_q_pool"],
                        "n_t_pool": slice_meta[sname]["n_t_pool"],
                        "n_q_with_rel": m_ext["queries"],
                        "n_fold_groups": m_ext["n_fold_groups"],
                        "method": label,
                        "mean_sens_1fp": f"{m_ext['mean']:.6f}",
                        "q_ci_lo": f"{m_ext['q_ci_lo']:.6f}",
                        "q_ci_hi": f"{m_ext['q_ci_hi']:.6f}",
                        "g_ci_lo": f"{m_ext['g_ci_lo']:.6f}",
                        "g_ci_hi": f"{m_ext['g_ci_hi']:.6f}",
                        "pr_auc": f"{m_ext['pr_auc']:.6f}",
                        "found_0.1": f"{m_ext['found_0.1']:.6f}",
                        "found_1.0": f"{m_ext['found_1.0']:.6f}",
                        "found_10.0": f"{m_ext['found_10.0']:.6f}",
                    })
            del R

        ds_out["verification"]["max_abs_diff_vs_v221_ref"] = float(max_ref_diff)

        bases = ("ICARUS (default)", "ICARUS", "ICARUS --fast", "LoL-align")
        for sname, _, _ in slices:
            for rd in ("main", "beside"):
                rng = np.random.default_rng(SEED)
                for base in bases:
                    if (sname, rd, base) not in per_slice:
                        continue
                    pq_b, rows_b = per_slice[(sname, rd, base)]
                    grp_b = group[rows_b]
                    for (sn2, rd2, lab), (pq_o, rows_o) in per_slice.items():
                        if (sn2, rd2) != (sname, rd) or lab == base:
                            continue
                        assert np.array_equal(rows_b, rows_o)
                        d = pq_b - pq_o
                        ci = boot_paired_fast(d, grp_b, rng)
                        rel_pct = 100.0 * d.mean() / pq_o.mean() if pq_o.mean() > 0 else float("nan")
                        q_sig = (ci[0] > 0) or (ci[1] < 0)
                        g_sig = (ci[2] > 0) or (ci[3] < 0)
                        paired_rows.append({
                            "dataset": paper_name,
                            "reading": rd,
                            "slice": sname,
                            "n_q_with_rel": int(len(d)),
                            "base": base,
                            "other": lab,
                            "mean_base": f"{pq_b.mean():.6f}",
                            "mean_other": f"{pq_o.mean():.6f}",
                            "diff_base_minus_other": f"{d.mean():.6f}",
                            "rel_pct": f"{rel_pct:.3f}",
                            "q_ci_lo": f"{ci[0]:.6f}",
                            "q_ci_hi": f"{ci[1]:.6f}",
                            "g_ci_lo": f"{ci[2]:.6f}",
                            "g_ci_hi": f"{ci[3]:.6f}",
                            "q_sig_95": str(q_sig),
                            "g_sig_95": str(g_sig),
                        })

        ov_tests = {}
        for comp_name, slice_d, slice_o in [
            ("disjoint_all_vs_overlap_all", "disjoint_all_q", "overlap_all_q"),
            ("disjoint_pool_vs_overlap_pool", "disjoint_pool_q", "overlap_pool_q"),
        ]:
            ov_tests[comp_name] = {}
            for mname in ("ICARUS (default)", "ICARUS", "ICARUS --fast", "LoL-align", "Foldseek", "Reseek"):
                pq_d, _ = per_slice[(slice_d, "main", mname)]
                pq_o, _ = per_slice[(slice_o, "main", mname)]
                ov_tests[comp_name][mname] = two_sample_boot_diff(pq_o, pq_d, seed=SEED)
            gap_d = per_slice[(slice_d, "main", "ICARUS (default)")][0] - per_slice[(slice_d, "main", "ICARUS")][0]
            gap_o = per_slice[(slice_o, "main", "ICARUS (default)")][0] - per_slice[(slice_o, "main", "ICARUS")][0]
            ov_tests[comp_name]["default_minus_exhaustive_gap"] = two_sample_boot_diff(gap_o, gap_d, seed=SEED)
            lol_d = per_slice[(slice_d, "main", "ICARUS (default)")][0] - per_slice[(slice_d, "main", "LoL-align")][0]
            lol_o = per_slice[(slice_o, "main", "ICARUS (default)")][0] - per_slice[(slice_o, "main", "LoL-align")][0]
            ov_tests[comp_name]["default_minus_lolalign_margin"] = two_sample_boot_diff(lol_o, lol_d, seed=SEED)
        ds_out["overlap_bias_tests"] = ov_tests

        summary["datasets"][set_name] = ds_out
        print(f"  Done {set_name} in {time.time() - ts:.1f}s", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "disjoint_af_metrics.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(metric_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(metric_rows)

    with open(OUT_DIR / "disjoint_af_paired.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(paired_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(paired_rows)

    (OUT_DIR / "disjoint_af_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved disjoint AlphaFold control outputs to {OUT_DIR} in {time.time() - t0:.1f}s total.", flush=True)


if __name__ == "__main__":
    main()
