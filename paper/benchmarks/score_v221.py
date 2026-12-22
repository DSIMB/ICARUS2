#!/usr/bin/env python3
"""Fair, blameless scorer for H2, H1-domains, H1-chains, and Swiss-Prot 546k (ICARUS v2.21.0).

Key methodological guarantees:
  1. NO mirroring (`mirror=False`) for any prefiltered search (`ICARUS (default)`,
     `ICARUS --fast`, `ICARUS (default) + tree`, Foldseek, LoL-align, Reseek).
     Only all-vs-all symmetric algorithms (`ICARUS --exhaustive`, `ICARUS --exhaustive + tree`,
     `ICARUS (E-value)`, `DALI`) fill the symmetric transpose of an exhaustive all-pairs matrix.
  2. H1 and Swiss-Prot competitors use native Foldseek `--mask-bfactor-threshold 70` and
     un-starved LoL-align (`foldseek search --alignment-type 3 -s 9.5 -e inf --max-seqs 2000`).
  3. Every program is scored identically across 4 transparent anti-leakage tiers from
     `data/v221_bench/purge/<set>_audit.tsv`:
       - tier0_full:           full frozen benchmark (all structures)
       - tier1_seq_clean_all:  purged of exact ID/UniProt/PDB + MMseqs2 (>=30% id or E<=1e-3)
                               against ALL training & tuning pools (dropped from both Q and T)
       - tier2_blameless_tm65: purged of tier1 + 3D near-duplicates (max TM >= 0.65) against
                               ALL training & tuning pools (dropped from both Q and T)
       - tier3_unseen_tm50:    queries strictly having ZERO fold-key overlap AND 3D max TM < 0.50
                               to every TRAIN_MODEL structure (evaluated on tier2 targets)

Usage:
  python3 score_v221.py h2|h1_domains|h1_chains|swissprot|all
"""
import collections
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('ICARUS_BENCHMARK_ROOT', HERE.parents[1]))
sys.path.insert(0, str(HERE / 'helpers'))
sys.path.insert(0, str(ROOT / 'report' / 'scripts'))
import curves  # noqa: E402

DATA = ROOT / 'data'
P = DATA / 'evalue' / 'probtest'
OLD_RUNS = DATA / 'report_2026-11' / 'runs'
V221 = DATA / 'v221_bench'
COMP = V221 / 'comp'
IC = V221 / 'icarus'
PURGE = V221 / 'purge'
EVAL = V221 / 'eval'
SEED = 20261102
DRAWS = 2000
LEVELS = (0.1, 1.0, 10.0)


def norm(name, idx):
    n = str(name).strip().split('/')[-1]
    for cut in ('', '.gz', '.pdb', '.ent', '.cif'):
        if cut and n.endswith(cut):
            n = n[:-len(cut)]
        if n in idx:
            return n
    for sep in (':', '_', ' '):
        m = n.rsplit(sep, 1)[0]
        if m in idx:
            return m
        if m.endswith('.pdb') and m[:-4] in idx:
            return m[:-4]
    return None


def strip(n):
    n = str(n).split('/')[-1]
    for s in ('.gz', '.pdb', '.cif'):
        if n.endswith(s):
            n = n[:-len(s)]
    return n


def read_table(path, names, qcol, tcol, vcol, larger, sep='\t', header=None, mirror=False, prob_tb=False):
    pos = {q: k for k, q in enumerate(names)}
    n = len(names)
    S = np.full((n, n), -np.inf)
    rep = collections.Counter()
    cache = {}

    def index(col):
        for u in pd.unique(col):
            if u not in cache:
                m = norm(str(u), pos)
                assert m is not None, f'{path}: unknown structure ({u})'
                cache[u] = pos[m]
        return col.map(cache).to_numpy(np.int64)

    kw = dict(sep=sep, dtype=str, keep_default_na=False, chunksize=4_000_000)
    if header is None:
        kw.update(header=None)
    for d in pd.read_csv(path, **kw):
        if header is None:
            d = d[d[qcol].str.lower() != 'query']
        if 'status' in d.columns:
            d = d[d['status'].isin(['ok', ''])]
        qi, ti = index(d[qcol]), index(d[tcol])
        if prob_tb:
            raw = d['prob'].astype(float).to_numpy() + 1e-6 * d['lolscore'].astype(float).to_numpy()
        else:
            raw = d[vcol].replace({'NA': 'nan', '': 'nan'}).astype(float).to_numpy()
        ok = np.isfinite(raw)
        rep['rows'] += len(d)
        qi, ti, v = qi[ok], ti[ok], (raw[ok] if larger else -raw[ok])
        o = np.argsort(-v, kind='stable')
        flat, v = (qi * n + ti)[o], v[o]
        u, first = np.unique(flat, return_index=True)
        S.flat[u] = np.maximum(S.flat[u], v[first])
    np.fill_diagonal(S, -np.inf)
    if mirror:
        T = S.T.copy()
        fill = np.isneginf(S) & np.isfinite(T)
        S[fill] = T[fill]
        rep['mirrored'] = int(fill.sum())
    rep['ordered_pairs'] = int(np.isfinite(S).sum())
    R = np.where(np.isfinite(S), -S, np.inf)
    return R, dict(rep)


def read_tmalign(d, names, sub):
    pos = {q: k for k, q in enumerate(names)}
    n = len(names)
    S = np.full((n, n), -np.inf)
    for q in (names[r] for r in sub):
        i = pos[q]
        with open(d / f'{q}.tsv') as f:
            for line in f:
                if line.startswith('#') or not line.strip():
                    continue
                x = line.rstrip('\n').split('\t')
                if len(x) < 4:
                    continue
                j = pos[norm(x[1], pos)]
                if j != i:
                    S[i, j] = max(S[i, j], min(float(x[2]), float(x[3])))
    return np.where(np.isfinite(S), -S, np.inf), {'queries': len(sub)}


def read_dali(path, names):
    pos = {q: k for k, q in enumerate(names)}
    n = len(names)
    Z = np.full((n, n), -np.inf)
    for r in csv.DictReader(open(path), delimiter='\t'):
        if r['z_score'] != 'NA':
            i, j = pos[r['query']], pos[r['target']]
            Z[i, j] = Z[j, i] = max(Z[i, j], float(r['z_score']))
    np.fill_diagonal(Z, -np.inf)
    return np.where(np.isfinite(Z), -Z, np.inf), {}


def read_usalign(path, names):
    d = pd.read_csv(path, sep='\t', usecols=['query', 'target', 'tm_q', 'tm_t', 'status'], dtype=str, keep_default_na=False)
    d = d[d['status'] == 'ok']
    pos = {q: k for k, q in enumerate(names)}
    n = len(names)
    S = np.full((n, n), -np.inf)
    qi = d['query'].map(lambda x: pos[norm(x, pos)]).to_numpy()
    ti = d['target'].map(lambda x: pos[norm(x, pos)]).to_numpy()
    v = np.minimum(d['tm_q'].astype(float).to_numpy(), d['tm_t'].astype(float).to_numpy())
    o = np.argsort(v, kind='stable')
    S[qi[o], ti[o]] = v[o]
    np.fill_diagonal(S, -np.inf)
    return np.where(np.isfinite(S), -S, np.inf), {'rows': len(d)}


def boot_paired(diff, groups, rng):
    n = len(diff)
    if n == 0:
        return [0.0, 0.0, 0.0, 0.0]
    q = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(DRAWS)])
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(ug))]
    gm = []
    for _ in range(DRAWS):
        pick = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([members[g] for g in pick])
        gm.append(diff[idx].mean())
    return [float(np.percentile(q, 2.5)), float(np.percentile(q, 97.5)),
            float(np.percentile(gm, 2.5)), float(np.percentile(gm, 97.5))]


def evaluate_matrix(R, T, F, q_rows, t_cols=None):
    if t_cols is not None:
        R = R[np.ix_(q_rows, t_cols)]
        T = T[np.ix_(q_rows, t_cols)]
        F = F[np.ix_(q_rows, t_cols)]
    else:
        R, T, F = R[q_rows], T[q_rows], F[q_rows]
    # Keep only queries with at least one true relative among the active targets
    has_rel = T.sum(1) > 0
    R, T, F = R[has_rel], T[has_rel], F[has_rel]
    if len(R) == 0:
        return np.array([]), has_rel, {'mean': None, 'queries': 0, 'found_at': {}, 'pr_auc': None, 'pr_curve': []}
    pq = curves.per_query_first_fp(R, T, F, ties=0.5)
    if not np.any(np.isfinite(R) & (T | F)):
        return pq, has_rel, {
            'mean': float(pq.mean()),
            'queries': int(len(pq)),
            'found_at': {str(v): 0.0 for v in LEVELS},
            'pr_auc': 0.0,
            'pr_curve': [],
        }
    prec, rec, _ = curves.pr_curve(R, T, F)
    found = {str(v): curves.found_at(R, T, F, v) for v in LEVELS}
    pc, rc = curves.thin_curve(prec, rec)
    return pq, has_rel, {
        'mean': float(pq.mean()),
        'queries': int(len(pq)),
        'found_at': found,
        'pr_auc': float(curves.pr_auc(prec, rec)),
        'pr_curve': [[a, b] for a, b in zip(pc, rc)],
    }


def load_tiers(set_name, names):
    """Return dict tier_name -> (q_mask_bool, t_mask_bool)."""
    n = len(names)
    tiers = {'tier0_full': (np.ones(n, bool), np.ones(n, bool))}
    audit_path = PURGE / f'{set_name}_audit.tsv'
    if not audit_path.exists():
        return tiers
    by_name = {}
    with open(audit_path) as fh:
        for r in csv.DictReader(fh, delimiter='\t'):
            by_name[r['name']] = r
    t1_mod = np.array([int(by_name[s]['tier1_seq_clean_model']) == 1 for s in names], bool)
    t1_all = np.array([int(by_name[s]['tier1_seq_clean_all']) == 1 for s in names], bool)
    t2_mod = np.array([int(by_name[s]['tier2_tm65_model']) == 1 for s in names], bool)
    t2_tm65 = np.array([int(by_name[s]['tier2_tm65_all']) == 1 for s in names], bool)
    t2_tm70 = np.array([int(by_name[s]['tier2_tm70_all']) == 1 for s in names], bool)
    t3_unseen = np.array([int(by_name[s]['tier3_unseen_tm50']) == 1 for s in names], bool)
    tiers['tier1_seq_clean_model'] = (t1_mod, t1_mod)
    tiers['tier1_seq_clean_all'] = (t1_all, t1_all)
    tiers['tier2_blameless_tm65_model'] = (t2_mod, t2_mod)
    tiers['tier2_blameless_tm65_all'] = (t2_tm65, t2_tm65)
    tiers['tier2_blameless_tm70_all'] = (t2_tm70, t2_tm70)
    # Tier 3: unseen-fold queries evaluated against tier2_model clean targets (and full targets for max-recall check)
    tiers['tier3_unseen_tm50'] = (t3_unseen, t2_mod)
    return tiers


def programs_h(set_name):
    C = P / 'comp' / set_name
    K = OLD_RUNS / 'comp' / set_name
    I = IC / set_name
    FC = COMP / set_name
    h1 = set_name.startswith('h1')
    out = []
    # ICARUS v2.21.0 runs
    if (I / 'exhaustive.tsv').exists():
        out += [
            ('ICARUS', lambda n: read_table(I / 'exhaustive.tsv', n, 'query', 'target', 'prob_logodds', True, header=0, mirror=True)),
            ('ICARUS (E-value)', lambda n: read_table(I / 'exhaustive.tsv', n, 'query', 'target', 'evalue', False, header=0, mirror=True)),
        ]
    if (I / 'exhaustive_tree.tsv').exists():
        out.append(('ICARUS + tree', lambda n: read_table(I / 'exhaustive_tree.tsv', n, 'query', 'target', 'tree', True, header=0, mirror=True)))
    # Prefiltered ICARUS v2.21.0 runs: strictly ONE-WAY (mirror=False!)
    if (I / 'default.tsv').exists():
        out.append(('ICARUS (default)', lambda n: read_table(I / 'default.tsv', n, 'query', 'target', 'prob_logodds', True, header=0, mirror=False)))
    if (I / 'default_tree.tsv').exists():
        out.append(('ICARUS (default) + tree', lambda n: read_table(I / 'default_tree.tsv', n, 'query', 'target', 'tree', True, header=0, mirror=False)))
    if (I / 'fast.tsv').exists():
        out.append(('ICARUS --fast', lambda n: read_table(I / 'fast.tsv', n, 'query', 'target', 'prob_logodds', True, header=0, mirror=False)))
    # Competitors: native pLDDT-masked Foldseek + fair LoL-align for H1; existing runs for H2
    if h1:
        out += [
            ('Foldseek', lambda n: read_table(FC / 'foldseek.default.m8.gz', n, 0, 1, 10, False)),
            ('Foldseek, every pair', lambda n: read_table(FC / 'foldseek.exhaustive.m8.gz', n, 0, 1, 10, False)),
            ('LoL-align', lambda n: read_table(FC / 'lolalign.tsv.gz', n, 'query', 'target', 'lolscore', True, header=0)),
            ('LoL-align (probability)', lambda n: read_table(FC / 'lolalign.tsv.gz', n, 'query', 'target', None, True, header=0, prob_tb=True)),
            ('Reseek', lambda n: read_table(C / 'masked' / 'reseek.sensitive.fold.tsv', n, 0, 1, 2, False)),
        ]
    else:
        sub_idx = np.array([0])  # placeholder; read_tmalign loads subset dynamically
        out += [
            ('Foldseek', lambda n: read_table(C / 'foldseek.default.m8', n, 0, 1, 10, False)),
            ('Foldseek, every pair', lambda n: read_table(C / 'foldseek.exhaustive.m8', n, 0, 1, 10, False)),
            ('LoL-align', lambda n: read_table(K / 'lolalign.tsv.gz', n, 'query', 'target', 'lolscore', True, header=0)),
            ('LoL-align (probability)', lambda n: read_table(K / 'lolalign.tsv.gz', n, 'query', 'target', None, True, header=0, prob_tb=True)),
            ('Reseek', lambda n: read_table(C / 'reseek.sensitive.fold.tsv', n, 0, 1, 2, False)),
            ('TM-align', lambda n: read_tmalign(C / 'tmalign', n, subset_h2(n))),
            ('DALI', lambda n: read_dali(C / 'dali' / 'dali.tsv', n)),
            ('KPAX', lambda n: read_table(K / 'kpax.tsv.gz', n, 'query', 'target', 'G', True, header=0)),
            ('KPAX flexible', lambda n: read_table(K / 'kpax_flex.tsv.gz', n, 'query', 'target', 'G', True, header=0)),
            ('US-align -mm 7', lambda n: read_usalign(K / 'usalign_mm7.tsv.gz', n)),
        ]
    return out


def subset_h2(names):
    pos = {q: k for k, q in enumerate(names)}
    return np.array([pos[x.strip()] for x in open(P / 'subset_h2.txt') if x.strip()])


def score_h(set_name):
    z = np.load(P / f'labels_{set_name}.npz', allow_pickle=True)
    names = [str(x) for x in z['names']]
    n = len(names)
    keys = json.loads(str(z['keys']))
    group = np.array([k[0] if k else 'none' for k in keys])
    readings = {'main': (z['TA'].copy(), z['R2'].copy()), 'beside': (z['related'].copy(), z['R1'].copy())}
    for T, F in readings.values():
        np.fill_diagonal(T, False)
        np.fill_diagonal(F, False)
    sub = subset_h2(names) if set_name == 'h2' else None
    tiers = load_tiers(set_name, names)

    EVAL.mkdir(parents=True, exist_ok=True)
    out = {'set': set_name, 'structures': n, 'tiers': {}, 'sources': {}, 'missing': []}
    per_full = {}
    slow_only = {'TM-align', 'DALI', 'KPAX', 'KPAX flexible', 'US-align -mm 7'}

    for tname, (qm, tm) in tiers.items():
        out['tiers'][tname] = {
            'n_queries_pool': int(qm.sum()),
            'n_targets_pool': int(tm.sum()),
            'readings': {},
        }

    per_tier = {}
    for label, reader in programs_h(set_name):
        try:
            R, rep = reader(names)
        except (FileNotFoundError, AssertionError, KeyError, ValueError) as e:
            out['missing'].append(f'{label}: {e}')
            continue
        out['sources'][label] = rep
        for tname, (qm, tm) in tiers.items():
            q_all = np.flatnonzero(qm)
            t_all = np.flatnonzero(tm)
            q_sub = np.array([r for r in sub if qm[r]]) if sub is not None else None
            for rd, (T, F) in readings.items():
                res = out['tiers'][tname]['readings'].setdefault(rd, {'all queries': {}, '300 queries': {}})
                if label not in slow_only:
                    pq, mask, m = evaluate_matrix(R, T, F, q_all, t_all)
                    res['all queries'][label] = m
                    per_tier[(tname, rd, 'all', label)] = (pq, q_all[mask])
                    if tname == 'tier0_full':
                        per_full[f'{rd}|all|{label}'] = pq
                if q_sub is not None and len(q_sub) > 0:
                    pq, mask, m = evaluate_matrix(R, T, F, q_sub, t_all)
                    res['300 queries'][label] = m
                    per_tier[(tname, rd, '300', label)] = (pq, q_sub[mask])
                    if tname == 'tier0_full':
                        per_full[f'{rd}|300|{label}'] = pq
        del R

    # Paired differences vs ICARUS bases
    rng = np.random.default_rng(SEED)
    bases = ('ICARUS', 'ICARUS (default)', 'ICARUS --fast', 'ICARUS + tree')
    for tname in tiers:
        for rd in readings:
            for scope in ('all', '300'):
                skey = 'all queries' if scope == 'all' else '300 queries'
                for base in bases:
                    if (tname, rd, scope, base) not in per_tier:
                        continue
                    pq_b, rows_b = per_tier[(tname, rd, scope, base)]
                    if len(pq_b) == 0:
                        continue
                    grp_b = group[rows_b]
                    for (tn2, rd2, sc2, lab), (pq_o, rows_o) in per_tier.items():
                        if (tn2, rd2, sc2) != (tname, rd, scope) or lab == base:
                            continue
                        assert np.array_equal(rows_b, rows_o)
                        d = pq_b - pq_o
                        out['tiers'][tname]['readings'][rd][skey][lab].setdefault('minus', {})[base] = (
                            [float(d.mean())] + boot_paired(d, grp_b, rng)
                        )

    # Mirror tier0_full at top level `readings` for easy compatibility with figure scripts
    out['readings'] = out['tiers']['tier0_full']['readings']
    (EVAL / f'{set_name}.json').write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
    np.savez_compressed(EVAL / f'{set_name}_perquery.npz', **per_full)
    print(f'\n=== {set_name} summary (main, all queries) ===')
    for tname in tiers:
        row = {k: (round(v['mean'], 4) if v['mean'] is not None else None) for k, v in out['tiers'][tname]['readings']['main']['all queries'].items()
               if isinstance(v, dict) and 'mean' in v}
        nq = next((v['queries'] for v in out['tiers'][tname]['readings']['main']['all queries'].values()
                   if isinstance(v, dict) and 'queries' in v), 0)
        print(f'  {tname} (Q={nq}, T={out["tiers"][tname]["n_targets_pool"]}): {row}')
    if out['missing']:
        print('  missing:', out['missing'])


def score_swissprot():
    lab = np.load(DATA / 'evalue' / 'next' / 'partB' / 'labels.npz', allow_pickle=True)
    qn = [str(x) for x in np.load(DATA / 'precluster' / 'step2' / 'leads' / 'truth_B.npz')['names']]
    qpos = {str(q): k for k, q in enumerate(lab['queries'])}
    tpos = {str(t): k for k, t in enumerate(lab['targets'])}
    rows = [qpos[q] for q in qn]
    nt = len(tpos)
    readings = {'other folds': 'R1', 'look-alikes': 'R2'}
    T = lab['TA'][rows]
    nrel = T.sum(1).astype(float)
    qi = {q: i for i, q in enumerate(qn)}

    def load_sp(path, qcol, tcol, vcol, larger, header='infer', names=None, prob_tb=False):
        d = pd.read_csv(path, sep='\t', header=0 if header == 'infer' else None, names=names,
                        dtype=str, keep_default_na=False)
        d = d[d[qcol].astype(str).str.lower() != 'query']
        if 'status' in d.columns:
            d = d[d['status'].isin(['ok', ''])]
        if prob_tb:
            v = d['prob'].astype(float) + 1e-6 * d['lolscore'].astype(float)
        else:
            v = d[vcol].replace({'NA': 'nan', '': 'nan'}).astype(float)
        out_df = pd.DataFrame({'q': d[qcol].map(strip), 't': d[tcol].map(strip), 'v': v if larger else -v})
        return out_df[np.isfinite(out_df['v'])]

    I = IC / 'swissprot'
    FC = COMP / 'swissprot'
    progs = [
        ('ICARUS', lambda: load_sp(I / 'exhaustive.tsv', 'query', 'target', 'prob_logodds', True)),
        ('ICARUS (default)', lambda: load_sp(I / 'default.tsv', 'query', 'target', 'prob_logodds', True)),
        ('ICARUS --fast', lambda: load_sp(I / 'fast.tsv', 'query', 'target', 'prob_logodds', True)),
        ('ICARUS --fast + tree', lambda: load_sp(I / 'fast_tree.tsv', 'query', 'target', 'tree', True)),
        ('ICARUS (default) + tree', lambda: load_sp(I / 'default_tree.tsv', 'query', 'target', 'tree', True)),
        ('ICARUS + tree', lambda: load_sp(I / 'default_tree.tsv', 'query', 'target', 'tree', True)),
        ('ICARUS --exhaustive + tree', lambda: load_sp(I / 'exhaustive_tree.tsv', 'query', 'target', 'tree', True)),
        ('Foldseek', lambda: load_sp(FC / 'foldseek.m8.gz', 0, 1, 2, False, header=None, names=list(range(17)))),
        ('Reseek', lambda: load_sp(FC / 'reseek.sensitive.fold.tsv.gz', 0, 1, 2, False, header=None, names=[0, 1, 2, 3])),
        ('LoL-align', lambda: load_sp(FC / 'lolalign.tsv.gz', 'query', 'target', 'lolscore', True)),
        ('LoL-align (probability)', lambda: load_sp(FC / 'lolalign.tsv.gz', 'query', 'target', None, True, prob_tb=True)),
    ]

    EVAL.mkdir(parents=True, exist_ok=True)
    out = {'queries': len(qn), 'labelled targets': nt, 'relatives (TA)': int(nrel.sum()),
           'readings': {}, 'sources': {}, 'missing': []}
    per = {}
    for name, fn in progs:
        try:
            d = fn()
        except (FileNotFoundError, KeyError, ValueError) as e:
            out['missing'].append(f'{name}: {e}')
            continue
        d = d[d['q'].isin(qi) & d['t'].isin(tpos)]
        R = np.full((len(qn), nt), np.inf)
        ii = d['q'].map(qi).to_numpy()
        jj = d['t'].map(tpos).to_numpy()
        v = d['v'].to_numpy()
        o = np.argsort(v, kind='stable')
        R[ii[o], jj[o]] = -v[o]
        out['sources'][name] = {'labelled_pairs': int(np.isfinite(R).sum()), 'rows': int(len(d))}
        for rd, key in readings.items():
            F = lab[key][rows]
            pq = curves.per_query_first_fp(R, T, F, ties=0.5, nrel=nrel)
            prec, rec, _ = curves.pr_curve(R, T, F, nrel=nrel)
            pc, rc = curves.thin_curve(prec, rec)
            out['readings'].setdefault(rd, {})[name] = {
                'mean': float(pq.mean()),
                'interval': list(curves.boot_mean(pq, seed=SEED)[1:]),
                'found_at': {str(x): curves.found_at(R, T, F, x, total=int(nrel.sum())) for x in LEVELS},
                'pr_auc': float(curves.pr_auc(prec, rec)),
                'pr_curve': [[a, b] for a, b in zip(pc, rc)],
            }
            per[(rd, name)] = pq
        del R

    grp = lab['group'][rows]
    rng = np.random.default_rng(SEED)
    for rd in readings:
        for bname in ('ICARUS', 'ICARUS (default)', 'ICARUS --fast', 'ICARUS + tree',
                      'ICARUS --fast + tree', 'ICARUS (default) + tree', 'ICARUS --exhaustive + tree'):
            if (rd, bname) not in per:
                continue
            for (r2, name), pq in per.items():
                if r2 != rd or name == bname:
                    continue
                d = per[(rd, bname)] - pq
                out['readings'][rd][name].setdefault('minus', {})[bname] = [float(d.mean())] + boot_paired(d, grp, rng)

    (EVAL / 'swissprot.json').write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
    np.savez_compressed(EVAL / 'swissprot_perquery.npz', **{'|'.join(k): v for k, v in per.items()})
    print('\n=== swissprot summary ===')
    for rd in readings:
        print(' ', rd, {k: round(v['mean'], 4) for k, v in out['readings'].get(rd, {}).items()})
    if out['missing']:
        print('  missing:', out['missing'])


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if arg == 'all':
        for s in ('h2', 'h1_domains', 'h1_chains'):
            score_h(s)
        score_swissprot()
    elif arg == 'swissprot':
        score_swissprot()
    else:
        score_h(arg)


if __name__ == '__main__':
    main()
