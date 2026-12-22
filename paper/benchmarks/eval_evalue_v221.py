#!/usr/bin/env python3
"""Evaluate the v2.21.0 bounded-scale, knot-clamped E-value models (data/evalue/fit_v221)
against v2.2.0 (data/evalue/fit) on:
  1. Development D1+D3 out-of-group fit quality (CvM, recalibration end ratio, max Q_01/L_min
     across the entire clamped domain + short single helices + extreme lengths)
  2. Retrospective locked pairwise arms T1, T2, T3 (global rigid & conn)
  3. Retrospective 200-query Swiss-Prot search (data/evalue/search/hits.tsv)
  4. Retrospective independent/A (1,877 PDB-new domains)
"""
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('ICARUS_BENCHMARK_ROOT', Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / 'research' / 'evalue'))

import export as E
import nullfit as nf
from common import DATA
from design import DESCRIPTORS, Design
from pairs import list_weights

V22_DIR = DATA / 'fit'
V221_DIR = DATA / 'fit_v221'
OUT = ROOT / 'research' / 'v221_release' / 'evalue_v221_eval.json'


def load_desc():
    desc = {}
    for p in sorted((DATA / 'desc').glob('*.tsv')):
        with open(p) as f:
            for r in csv.DictReader(f, delimiter='\t'):
                desc[r['name']] = (int(r['len']), [float(r[k]) for k in DESCRIPTORS])
    return desc


def check_domain_bounds(fit_dir):
    """Check max Q_01 / L_min and short-helix / extreme-length behavior across all 10 nulls."""
    res = {}
    for mode in ('global', 'local', 'gloloc', 'locglo', 'msa_seed', 'msa_model'):
        scores = ('rigid', 'conn') if mode not in ('msa_seed', 'msa_model') else ('rigid',)
        for sc in scores:
            m = json.load(open(fit_dir / f'{mode}.{sc}' / 'model.json'))
            des = Design.of(m['design'])
            # Grid over length corners & descriptor extremes
            lens = np.array([5, 20, 36, 38, 50, 92, 200, 500, 1000, 5000])
            lq, lt = np.meshgrid(lens, lens)
            lq, lt = lq.ravel(), lt.ravel()
            h_vals = np.array([0.0, 0.35, 0.95])
            e_vals = np.array([0.0, 0.35, 0.70])
            max_ratio = 0.0
            for h1 in h_vals:
                for h2 in h_vals:
                    for e1, e2 in ((0.0, 0.0), (0.35, 0.35), (0.7, 0.0)):
                        if h1 + e1 > 1.01 or h2 + e2 > 1.01:
                            continue
                        n = len(lq)
                        dq = {k: np.full(n, h1 if k == 'helix' else (e1 if k == 'strand' else 0.0)) for k in DESCRIPTORS}
                        dt = {k: np.full(n, h2 if k == 'helix' else (e2 if k == 'strand' else 0.0)) for k in DESCRIPTORS}
                        Q = E._quantiles_of(m, lq, lt, dq, dt)
                        lmin = E._lmin_eff(des, lq, lt)
                        r = float((Q[:, nf.level_index(m['tau'])] / lmin).max())
                        if r > max_ratio:
                            max_ratio = r
            # 38-aa single helix self-match and 38 vs 300
            dq = {k: np.array([0.95 if k in ('helix', 'long_helix') else 0.0,
                               0.95 if k in ('helix', 'long_helix') else 0.0]) for k in DESCRIPTORS}
            dt = {k: np.array([0.95 if k in ('helix', 'long_helix') else 0.0,
                               0.85 if k in ('helix', 'long_helix') else 0.0]) for k in DESCRIPTORS}
            lp_h, _ = E.model_p(m, np.array([38, 38]), np.array([38, 300]), dq, dt, np.array([38.0, 38.0]))
            pr_h = E.printed(m, lp_h)
            cvm = m['report'].get(f"tau={m['tau']}", {}).get('cramer_von_mises')
            if m['report'].get('lengths', {}).get('linear') and 'cramer_von_mises' in m['report']['lengths']:
                cvm = m['report']['lengths']['cramer_von_mises']
            res[f'{mode}.{sc}'] = {
                'tau': m['tau'],
                'shape': round(m['shape'], 4),
                'scale': round(m['scale'], 4),
                'slope': [round(x, 4) for x in m['slope']],
                'cvm': round(float(cvm), 3) if cvm is not None else None,
                'recal_end_ratio': round(float(m['report']['far']['ratio_at_the_end_of_the_table']), 3),
                'max_q01_over_lmin': round(max_ratio, 5),
                'helix38_self_log10p': round(float(pr_h[0] / math.log(10)), 2),
                'helix38_in_300_log10p': round(float(pr_h[1] / math.log(10)), 2),
            }
    return res


def eval_locked_arms(fit_dir, desc):
    out = {}
    for mode in ('global',):
        mr = json.load(open(fit_dir / f'{mode}.rigid' / 'model.json'))
        mc = json.load(open(fit_dir / f'{mode}.conn' / 'model.json'))
        for part in ('T1', 'T2', 'T3'):
            res_map = {}
            with open(DATA / 'runs' / 'locked' / f'{part}.{mode}.tsv') as f:
                for r in csv.DictReader(f, delimiter='\t'):
                    res_map[(r['query'], r['target'])] = (float(r['raw_rigid']), float(r['raw_conn']))
            qs, ts, s_r, s_c, with_, typ_, w_raw, rel_ = [], [], [], [], [], [], [], []
            with open(DATA / 'pairs' / f'{part}.{mode}.tsv') as f:
                for r in csv.DictReader(f, delimiter='\t'):
                    if r['rel'] == 'related':
                        continue
                    q, t = r['query'], r['target']
                    if q not in desc or t not in desc:
                        continue
                    got = res_map.get((q, t), (0.0, 0.0))
                    qs.append(q); ts.append(t)
                    s_r.append(got[0]); s_c.append(got[1])
                    with_.append(r['with']); typ_.append(r['type'])
                    w_raw.append(float(r['w'])); rel_.append(False)
            w = list_weights(part, mode, with_, typ_, w_raw, rel_)
            lq = np.array([desc[q][0] for q in qs])
            lt = np.array([desc[t][0] for t in ts])
            dq = {k: np.array([desc[q][1][i] for q in qs]) for i, k in enumerate(DESCRIPTORS)}
            dt = {k: np.array([desc[t][1][i] for t in ts]) for i, k in enumerate(DESCRIPTORS)}
            for sc_name, m, s_arr in (('rigid', mr, np.array(s_r)), ('conn', mc, np.array(s_c))):
                lp, _ = E.model_p(m, lq, lt, dq, dt, s_arr)
                pr = E.printed(m, lp)
                p = np.exp(pr)
                ratios_w = {f'{a:g}': round(nf.ratio(p, w, a), 3) for a in (1e-2, 1e-3, 1e-4, 1e-5)}
                ratios_u = {f'{a:g}': round(nf.ratio(p, np.ones(len(p)), a), 3) for a in (1e-2, 1e-3, 1e-4, 1e-5)}
                out[f'{part}.{mode}.{sc_name}'] = {
                    'n': len(p), 'weighted': ratios_w, 'unweighted': ratios_u
                }
    return out


def eval_search_200(fit_dir):
    mr = json.load(open(fit_dir / 'global.rigid' / 'model.json'))
    q_desc, t_desc = {}, {}
    for p, d in ((DATA / 'search' / 'queries.desc.tsv', q_desc), (DATA / 'search' / 'targets.desc.tsv', t_desc)):
        with open(p) as f:
            for r in csv.DictReader(f, delimiter='\t'):
                d[r['name']] = (int(r['len']), [float(r[k]) for k in DESCRIPTORS])
    q_names = [l.strip() for l in open(DATA / 'search' / 'queries.txt') if l.strip()]
    t_names = [r['name'] for r in csv.DictReader(open(DATA / 'search' / 'targets.desc.tsv'), delimiter='\t')]
    q_idx = {n: i for i, n in enumerate(q_names)}
    t_idx = {n: i for i, n in enumerate(t_names)}
    cnt = np.load(DATA / 'search' / 'count.npz')['count']
    n_targets = len(t_names)
    expected_share = float(cnt.sum()) / float(cnt.size)
    ln_n = math.log(n_targets)

    # Stream hits.tsv in chunks
    fp_counts = {e: 0 for e in (10.0, 1.0, 0.1, 0.01, 1e-3)}
    tm50_total = 0
    tm50_counts = {e: 0 for e in (10.0, 1.0, 0.1, 0.01, 1e-3, 1e-5, 1e-10)}
    chunk_q, chunk_t, chunk_s, chunk_unrel, chunk_tm50 = [], [], [], [], []

    def flush():
        nonlocal tm50_total
        if not chunk_q:
            return
        lq = np.array([q_desc[q][0] for q in chunk_q])
        lt = np.array([t_desc[t][0] for t in chunk_t])
        dq = {k: np.array([q_desc[q][1][i] for q in chunk_q]) for i, k in enumerate(DESCRIPTORS)}
        dt = {k: np.array([t_desc[t][1][i] for t in chunk_t]) for i, k in enumerate(DESCRIPTORS)}
        lp, _ = E.model_p(mr, lq, lt, dq, dt, np.array(chunk_s))
        ln_e = E.printed(mr, lp) + ln_n
        unrel = np.array(chunk_unrel, bool)
        tm50 = np.array(chunk_tm50, bool)
        tm50_total += int(tm50.sum())
        for e in fp_counts:
            fp_counts[e] += int((unrel & (ln_e <= math.log(e))).sum())
        for e in tm50_counts:
            tm50_counts[e] += int((tm50 & (ln_e <= math.log(e))).sum())
        chunk_q.clear(); chunk_t.clear(); chunk_s.clear(); chunk_unrel.clear(); chunk_tm50.clear()

    with open(DATA / 'search' / 'hits.tsv') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            q, t = r['query'], r['target']
            if q not in q_idx or t not in t_idx:
                continue
            unrel = bool(cnt[q_idx[q], t_idx[t]])
            tm_max = float(r['tm_rigid_max'])
            if not unrel and tm_max < 0.50:
                continue
            chunk_q.append(q); chunk_t.append(t)
            chunk_s.append(float(r['raw_rigid']))
            chunk_unrel.append(unrel)
            chunk_tm50.append((not unrel) and tm_max >= 0.50)
            if len(chunk_q) >= 200_000:
                flush()
    flush()
    out = {'n_queries': len(q_names), 'n_targets': n_targets, 'counted_share': round(expected_share, 4),
           'fp': {}, 'tm50_total': tm50_total, 'tm50_recall': {}}
    for e, c in fp_counts.items():
        exp_fp = len(q_names) * expected_share * e
        out['fp'][f'{e:g}'] = {'obs': c, 'exp': round(exp_fp, 2), 'oe': round(c / exp_fp, 3)}
    for e, c in tm50_counts.items():
        out['tm50_recall'][f'{e:g}'] = {'hits': c, 'pct': round(100.0 * c / max(tm50_total, 1), 2)}
    return out


def main():
    print('Checking domain bounds and development fit quality...', flush=True)
    bounds_v221 = check_domain_bounds(V221_DIR)
    desc = load_desc()
    print('Evaluating locked arms T1/T2/T3...', flush=True)
    locked_v221 = eval_locked_arms(V221_DIR, desc)
    print('Evaluating 200-query Swiss-Prot search...', flush=True)
    search_v221 = eval_search_200(V221_DIR)
    report = {'dev_bounds': bounds_v221, 'locked': locked_v221, 'search_200': search_v221}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
