#!/usr/bin/env python3
"""Leave-out test of the tree (ICARUS 2.21.0): score every arm on the SAME held-out queries and the SAME reduced
database, with the report's measures and paired bootstrap intervals.

  score_leaveout.py intree SET      add the column tree_in (the query read in the tree built WITH it: the set's full
                                    tree data/v221_bench/icarus/SET/db.ict, Tree::joined) to the leave-out rows, and
                                    check the Python port against the binary's column tree (query placed in reduced.ict)
  score_leaveout.py validate        reproduce the report's SCOPe40 numbers with this file's SCOPe40 scorer (full set)
  score_leaveout.py score SET       score every arm -> data/v221_bench/leaveout_tree/eval/SET.json, SET_perquery.npz
  score_leaveout.py table           -> report/values/tree_leaveout_v221.tsv

Measures.
- SCOPe40: the scoring of report/scripts/lol_scope40_meta.sh + bench_meta.noselfhit.awk (metafold rule, beta-propeller
  map data/v221_bench/icarus/scope40/eval/metafold_of_fold.tsv), written in Python so that the class sizes are those of
  the REDUCED database: a held-out query counts if the reduced database holds a family relative, a superfamily-only and a
  fold-only relative (the rule that gives the 3,566 queries on the full set); the metafold level over the queries with a
  metafold-only relative in it. Per query: hits best first, at a tie the wrong hit (another metafold) first; the
  relatives found before the first wrong hit, divided by the size of their class. Also the strict fold rule (empty map)
  and the group-weighted means (every family / superfamily / fold / metafold counting the same).
- H sets: research/v221_release/score_v221.py (read_table, evaluate_matrix: main reading TA vs R2, ties 0.5), queries
  restricted to the held-out ones and targets to the reduced database; a query counts if it keeps a TA relative there.
- Intervals: score_v221.boot_paired (2,000 draws; query draws, and draws of groups: first CATH key for H sets, SCOP fold
  for SCOPe40), seed 20261102; weighted SCOPe40 differences: weights.cluster_boot_diff (two-stage, seed 20261023).
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = Path(os.environ.get('ICARUS_BENCHMARK_ROOT', HERE.parents[2]))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'helpers'))
sys.path.insert(0, str(R / 'report' / 'scripts'))
import apply_tree_and_evalue as AT  # noqa: E402
import score_v221 as SV  # noqa: E402
import weights as WT  # noqa: E402

IC = R / 'data' / 'v221_bench' / 'icarus'
COMP = R / 'data' / 'v221_bench' / 'comp'
LO = R / 'data' / 'v221_bench' / 'leaveout_tree'
EV = LO / 'eval'
SEED = 20261102
LOOKUP = R / 'data' / 'lolalign' / 'analysis_repo' / 'scop_lookup.fix.tsv'
METAMAP = IC / 'scope40' / 'eval' / 'metafold_of_fold.tsv'


def exh(d):
    """The leave-out --exhaustive rows: the real run if there is one, else derive_exhaustive.py's rows."""
    return d / 'exhaustive_tree.tsv' if (d / 'exhaustive_tree.tsv').exists() else d / 'exhaustive_tree.derived.tsv'


def names_of(path):
    return [l.strip() for l in open(path) if l.strip()]


def base(p):
    return AT_base(p)


def AT_base(p):
    n = p.rstrip('/').split('/')[-1]
    for s in ('.gz', '.pdb', '.cif'):
        if n.endswith(s):
            n = n[:-len(s)]
    return n


# ------------------------------------------------------------------ tree_in (query read in the full tree)
def intree(set_name):
    d = LO / set_name
    full = AT.Tree(AT.load_ict(IC / set_name / 'db.ict'))
    red = AT.Tree(AT.load_ict(d / 'reduced.ict'))
    held = set(names_of(d / 'heldout.names'))
    reduced = {AT_base(p) for p in names_of(d / 'reduced.list')}
    assert set(red.names) == reduced, 'reduced.ict leaves != reduced.list'
    assert held.isdisjoint(red.names), 'a held-out query is a leaf of reduced.ict'
    assert held <= set(full.names) and reduced <= set(full.names)
    report = {'reduced_tree_leaves': red.n, 'full_tree_leaves': full.n,
              'heldout_in_reduced_tree': len(held & set(red.names))}
    for run in ('default_tree', 'exhaustive_tree'):
        src = d / f'{run}.tsv' if run == 'default_tree' else exh(d)
        df = pd.read_csv(src, sep='\t', dtype={'query': str, 'target': str}, keep_default_na=False,
                         usecols=lambda c: c in ('query', 'target', 'prob_logodds', 'tree'))
        lo = pd.to_numeric(df['prob_logodds'].replace({'NA': np.nan}), errors='coerce').to_numpy()
        tr = pd.to_numeric(df['tree'].replace({'NA': np.nan}), errors='coerce').to_numpy()
        tin = np.full(len(df), np.nan)
        tpy = np.full(len(df), np.nan)
        qs = df['query'].to_numpy()
        ts = df['target'].to_numpy()
        assert set(np.unique(qs)) <= held and set(np.unique(ts)) <= reduced
        starts = np.flatnonzero(np.r_[True, qs[1:] != qs[:-1]])
        ends = np.r_[starts[1:], len(df)]
        seen = set()
        for a, b in zip(starts, ends):
            q = qs[a]
            assert q not in seen, f'{run}: rows of {q} not together'
            seen.add(q)
            ti_full = np.array([full.idx[t] for t in ts[a:b]])
            ti_red = np.array([red.idx[t] for t in ts[a:b]])
            v = lo[a:b]
            ok = np.isfinite(v)
            jt = full.joined(full.idx[q])[ti_full]
            tin[a:b] = np.where(ok, 0.5 * (v + jt), v)
            # parity: the binary's placement in the reduced tree (Rust tree::column)
            if ok.any():
                sc = np.full(red.n, min(v[ok].min(), red.floor))
                sc[ti_red[ok]] = v[ok]
                _, pt = red.place(sc)
                tpy[a:b] = np.where(ok, 0.5 * (v + pt[ti_red]), v)
        both = np.isfinite(tpy) & np.isfinite(tr)
        err = np.abs(np.round(tpy[both], 3) - tr[both])
        report[run] = {'source': src.name, 'rows': int(len(df)), 'queries': len(seen),
                       'parity_rows': int(both.sum()), 'parity_max_abs_err': float(err.max() if len(err) else 0),
                       'parity_rows_err_gt_0.0015': int((err > 0.0015).sum())}
        out = pd.DataFrame({'query': qs, 'target': ts, 'prob_logodds': df['prob_logodds'],
                            'tree_in': [('NA' if not np.isfinite(x) else f'{x:.3f}') for x in tin]})
        out.to_csv(d / f'{run}.intree.tsv', sep='\t', index=False)
        print(run, report[run])
    (d / 'intree_check.json').write_text(json.dumps(report, indent=1) + '\n')


# ------------------------------------------------------------------ SCOPe40 scorer
def scop():
    look = {l.split()[0]: l.split()[1] for l in open(LOOKUP)}
    return look


def metamap(strict):
    if strict:
        return {}
    return {l.split('\t')[0]: l.split('\t')[1] for l in open(METAMAP) if l.strip()}


def scope_classes(look, mf):
    fam = {d: s for d, s in look.items()}
    sf = {d: '.'.join(s.split('.')[:3]) for d, s in look.items()}
    fo = {d: '.'.join(s.split('.')[:2]) for d, s in look.items()}
    me = {d: mf.get(fo[d], fo[d]) for d in look}
    return fam, sf, fo, me


def scope_denoms(queries, targets, look, mf):
    fam, sf, fo, me = scope_classes(look, mf)
    cf, cs, co, cm = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    for t in targets:
        cf[fam[t]] += 1
        cs[sf[t]] += 1
        co[fo[t]] += 1
        cm[me[t]] += 1
    tset = set(targets)
    out = {}
    for q in queries:
        s = 1 if q in tset else 0   # the query itself is never its own relative
        nf = cf[fam[q]] - s
        ns = cs[sf[q]] - s - nf
        no = co[fo[q]] - s - nf - ns
        nm = cm[me[q]] - s - nf - ns - no
        out[q] = (nf, ns, no, nm)
    return out


def load_pairs(path, vcol, larger, queries, targets, chunks=4_000_000):
    """query, target, score (larger better) of the rows whose query is in `queries` and target in `targets`."""
    qs, ts = set(queries), set(targets)
    parts = []
    for d in pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, chunksize=chunks,
                         usecols=lambda c: c in ('query', 'target', vcol)):
        d['query'] = d['query'].str.replace(r'\.pdb$', '', regex=True)
        d['target'] = d['target'].str.replace(r'\.pdb$', '', regex=True)
        d = d[d['query'].isin(qs) & d['target'].isin(ts) & (d['query'] != d['target'])]
        v = pd.to_numeric(d[vcol].replace({'NA': 'nan', '': 'nan'}), errors='coerce')
        parts.append(pd.DataFrame({'q': d['query'].to_numpy(), 't': d['target'].to_numpy(),
                                   'v': (v if larger else -v).to_numpy()}))
    df = pd.concat(parts, ignore_index=True)
    df = df[np.isfinite(df['v'])]
    # one score a pair (the best), as the awk sees a duplicated row twice: none expected
    df = df.sort_values('v', ascending=False).drop_duplicates(['q', 't'])
    return df


def scope_score(df, queries, targets, look, mf):
    """Per counted query: (family, superfamily, fold, metafold or nan). Returns dict q -> tuple, the counted queries."""
    fam, sf, fo, me = scope_classes(look, mf)
    den = scope_denoms(queries, targets, look, mf)
    counted = [q for q in queries if den[q][0] > 0 and den[q][1] > 0 and den[q][2] > 0]
    df = df[df['q'].isin(set(counted))].copy()
    cls = np.full(len(df), 4, np.int8)     # 0 fam, 1 sfam-only, 2 fold-only, 3 meta-only, 4 wrong

    def codes(m):
        u = {g: i for i, g in enumerate(sorted(set(m.values())))}
        c = {d: u[g] for d, g in m.items()}
        return df['q'].map(c).to_numpy(np.int64), df['t'].map(c).to_numpy(np.int64)
    fq, ft = codes(fam)
    sq, st = codes(sf)
    oq, ot = codes(fo)
    mq, mt = codes(me)
    cls[mq == mt] = 3
    cls[oq == ot] = 2
    cls[sq == st] = 1
    cls[fq == ft] = 0
    df['wrong'] = (cls == 4).astype(np.int8)
    df['cls'] = cls
    df = df.sort_values(['q', 'v', 'wrong'], ascending=[True, False, False], kind='mergesort')
    df['cw'] = df.groupby('q')['wrong'].cumsum()
    kept = df[(df['cw'] == 0) & (df['cls'] < 4)]
    cnt = kept.groupby(['q', 'cls']).size().unstack(fill_value=0)
    out = {}
    for x in counted:
        c = [int(cnt.at[x, k]) if (x in cnt.index and k in cnt.columns) else 0 for k in range(4)]
        nf, ns, no, nm = den[x]
        out[x] = (c[0] / nf, c[1] / ns, c[2] / no, (c[3] / nm) if nm > 0 else np.nan)
    return out, counted


def validate():
    look = scop()
    queries = names_of(R / 'data/lolalign/scope40/queries.txt')
    targets = list(look)
    for strict in (False, True):
        mf = metamap(strict)
        for name, path, col, larger in (
                ('icarus_default', IC / 'scope40/default_tree.tsv', 'prob_logodds', True),
                ('icarus_default_tree', IC / 'scope40/default_tree.tsv', 'tree', True)):
            if strict and name == 'icarus_default_tree':
                continue
            df = load_pairs(path, col, larger, queries, targets)
            pq, counted = scope_score(df, queries, targets, look, mf)
            rocx = IC / 'scope40' / ('eval_strict' if strict else 'eval') / f'{name}.rocx'
            ref = pd.read_csv(rocx, sep='\t', dtype={'NAME': str}).set_index('NAME')
            mine = np.array([pq[q][:3] for q in ref.index])
            theirs = ref[['FAM', 'SFAM', 'FOLD']].to_numpy(float)
            meta_m = np.array([pq[q][3] for q in ref.index])
            meta_t = pd.to_numeric(ref['META'], errors='coerce').to_numpy()
            ok_meta = np.allclose(np.nan_to_num(meta_m, nan=-1), np.nan_to_num(meta_t, nan=-1), atol=1e-5)
            print(f"{'strict' if strict else 'meta'} {name}: queries {len(counted)} vs rocx {len(ref)}; "
                  f"max |diff| fam/sfam/fold {np.abs(mine - theirs).max():.2e}; meta equal {ok_meta}; "
                  f"means {mine.mean(0).round(4)} meta {np.nanmean(meta_m):.4f}")


# ------------------------------------------------------------------ arms
def arms(set_name):
    d = LO / set_name
    old = IC / set_name
    a = [
        ('ICARUS default', d / 'default_tree.tsv', 'prob_logodds', False),
        ('ICARUS --exhaustive', exh(d), 'prob_logodds', False),
        ('default + tree, query outside the tree', d / 'default_tree.tsv', 'tree', False),
        ('--exhaustive + tree, query outside the tree', exh(d), 'tree', False),
        ('default + tree, query in the tree', d / 'default_tree.intree.tsv', 'tree_in', False),
        ('--exhaustive + tree, query in the tree', d / 'exhaustive_tree.intree.tsv', 'tree_in', False),
        ('old run: default + tree (report rows)', old / 'default_tree.tsv', 'tree', False),
        ('old run: default (report rows)', old / 'default_tree.tsv', 'prob_logodds', False),
        ('old run: --exhaustive + tree (report rows)', old / 'exhaustive_tree.tsv', 'tree', set_name != 'scope40'),
    ]
    if set_name == 'scope40':
        a.append(('LoL-align', R / 'data/lolalign/scope40/lolalign.tsv.gz', 'lolscore', False))
    elif set_name == 'h2':
        a.append(('LoL-align', R / 'data/report_2026-11/runs/comp/h2/lolalign.tsv.gz', 'lolscore', False))
        a.append(('LoL-align (probability)', R / 'data/report_2026-11/runs/comp/h2/lolalign.tsv.gz', 'PROB', False))
    else:
        a.append(('LoL-align', COMP / set_name / 'lolalign.tsv.gz', 'lolscore', False))
        a.append(('LoL-align (probability)', COMP / set_name / 'lolalign.tsv.gz', 'PROB', False))
    return a


PAIRS = [
    ('default + tree, query outside the tree', 'ICARUS default'),
    ('--exhaustive + tree, query outside the tree', 'ICARUS --exhaustive'),
    ('default + tree, query in the tree', 'ICARUS default'),
    ('--exhaustive + tree, query in the tree', 'ICARUS --exhaustive'),
    ('default + tree, query outside the tree', 'default + tree, query in the tree'),
    ('--exhaustive + tree, query outside the tree', '--exhaustive + tree, query in the tree'),
    ('default + tree, query outside the tree', 'old run: default + tree (report rows)'),
    ('ICARUS default', 'LoL-align'),
    ('ICARUS --exhaustive', 'LoL-align'),
    ('default + tree, query outside the tree', 'LoL-align'),
    ('--exhaustive + tree, query outside the tree', 'LoL-align'),
    ('default + tree, query in the tree', 'LoL-align'),
    ('--exhaustive + tree, query in the tree', 'LoL-align'),
]


def score_scope40():
    d = LO / 'scope40'
    look = scop()
    held = names_of(d / 'heldout.names')
    reduced = [AT_base(p) for p in names_of(d / 'reduced.list')]
    fold_of = {q: '.'.join(look[q].split('.')[:2]) for q in held}
    out = {'set': 'scope40', 'heldout': len(held), 'reduced_targets': len(reduced), 'rules': {},
           'exhaustive_source': exh(d).name}
    per = {}
    for rule, strict in (('metafold rule', False), ('strict fold rule', True)):
        mf = metamap(strict)
        res = {}
        perq = {}
        counted = None
        for label, path, col, _ in arms('scope40'):
            if not path.exists():
                res[label] = 'missing'
                continue
            df = load_pairs(path, col, True, held, reduced)
            pq, cnt = scope_score(df, held, reduced, look, mf)
            counted = cnt if counted is None else counted
            assert counted == cnt
            M = np.array([pq[q] for q in cnt], float)
            perq[label] = M
            res[label] = {'queries': len(cnt), 'rows': int(len(df)),
                          'mean': [float(np.nanmean(M[:, k])) for k in range(4)],
                          'metafold_queries': int(np.isfinite(M[:, 3]).sum())}
            print(rule, label, res[label]['mean'], len(cnt))
        lev = ('family', 'superfamily', 'fold', 'metafold')
        fam, sf, fo, me = scope_classes(look, mf)
        grp_level = {0: fam, 1: sf, 2: fo, 3: me}
        # weighted means (each group of the level the same)
        for label, M in perq.items():
            w = []
            for k in range(4):
                ok = np.isfinite(M[:, k])
                gs = [grp_level[k][q] for q, o in zip(counted, ok) if o]
                w.append(WT.cluster_boot(M[ok, k], gs)[0] if ok.any() else np.nan)
            res[label]['weighted_mean'] = w
        # paired differences
        rng = np.random.default_rng(SEED)
        diffs = []
        groups = np.array([fold_of[q] for q in counted])
        for a, b in PAIRS:
            if a not in perq or b not in perq:
                continue
            for k in range(4 if not strict else 3):
                x = perq[a][:, k] - perq[b][:, k]
                ok = np.isfinite(x)
                bp = SV.boot_paired(x[ok], groups[ok], rng)
                gs = [grp_level[k][q] for q, o in zip(counted, ok) if o]
                wd = WT.cluster_boot_diff(perq[a][ok, k], perq[b][ok, k], gs)
                diffs.append({'a': a, 'b': b, 'level': lev[k], 'queries': int(ok.sum()),
                              'mean_diff': float(x[ok].mean()), 'query_ci': bp[:2], 'group_ci': bp[2:],
                              'weighted_diff': wd[0], 'weighted_ci': [wd[1], wd[2]]})
        out['rules'][rule] = {'counted_queries': len(counted), 'programs': res, 'paired': diffs}
        per.update({f'{rule}|{k}': v for k, v in perq.items()})
        per[f'{rule}|__queries__'] = np.array(counted)
    EV.mkdir(parents=True, exist_ok=True)
    (EV / 'scope40.json').write_text(json.dumps(out, indent=1, default=float) + '\n')
    np.savez_compressed(EV / 'scope40_perquery.npz', **per)


def score_h(set_name):
    d = LO / set_name
    z = np.load(SV.P / f'labels_{set_name}.npz', allow_pickle=True)
    names = [str(x) for x in z['names']]
    pos = {n: i for i, n in enumerate(names)}
    keys = json.loads(str(z['keys']))
    group = np.array([k[0] if k else 'none' for k in keys])
    T, F = z['TA'].copy(), z['R2'].copy()
    np.fill_diagonal(T, False)
    np.fill_diagonal(F, False)
    held = names_of(d / 'heldout.names')
    reduced = [AT_base(p) for p in names_of(d / 'reduced.list')]
    qi = np.array(sorted(pos[x] for x in held))
    ti = np.array(sorted(pos[x] for x in reduced))
    assert len(set(qi) & set(ti)) == 0 and len(qi) + len(ti) == len(names)
    out = {'set': set_name, 'heldout': len(qi), 'reduced_targets': len(ti), 'programs': {}, 'paired': [],
           'exhaustive_source': exh(d).name}
    perq = {}
    rowsq = None
    for label, path, col, mirror in arms(set_name):
        if not path.exists():
            out['programs'][label] = 'missing'
            continue
        if col == 'PROB':
            Rm, rep = SV.read_table(path, names, 'query', 'target', None, True, header=0, prob_tb=True)
        else:
            Rm, rep = SV.read_table(path, names, 'query', 'target', col, True, header=0, mirror=mirror)
        pq, mask, m = SV.evaluate_matrix(Rm, T, F, qi, ti)
        rows = qi[mask]
        rowsq = rows if rowsq is None else rowsq
        assert np.array_equal(rows, rowsq)
        perq[label] = pq
        out['programs'][label] = {'queries': m['queries'], 'mean': m['mean'], 'source': rep}
        print(set_name, label, round(m['mean'], 4), m['queries'])
        del Rm
    rng = np.random.default_rng(SEED)
    grp = group[rowsq]
    for a, b in PAIRS + [('default + tree, query outside the tree', 'LoL-align (probability)'),
                         ('--exhaustive + tree, query outside the tree', 'LoL-align (probability)')]:
        if a not in perq or b not in perq:
            continue
        x = perq[a] - perq[b]
        bp = SV.boot_paired(x, grp, rng)
        out['paired'].append({'a': a, 'b': b, 'queries': int(len(x)), 'mean_diff': float(x.mean()),
                              'query_ci': bp[:2], 'group_ci': bp[2:]})
    out['counted_queries'] = int(len(rowsq))
    out['counted_names'] = [names[i] for i in rowsq]
    EV.mkdir(parents=True, exist_ok=True)
    (EV / f'{set_name}.json').write_text(json.dumps(out, indent=1, default=float) + '\n')
    np.savez_compressed(EV / f'{set_name}_perquery.npz', **perq)


sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels as _MT  # noqa: E402  (labels of the text)


def table():
    rows = ['set\treading\tlevel\tprogram\tqueries\tmean\tweighted_mean']
    drows = ['set\treading\tlevel\ta\tb\tqueries\ta_minus_b\tquery_lo\tquery_hi\tgroup_lo\tgroup_hi\tweighted_diff\tweighted_lo\tweighted_hi']
    lev = ('family', 'superfamily', 'fold', 'metafold')
    s = json.load(open(EV / 'scope40.json'))
    for rule, r in s['rules'].items():
        for p, v in r['programs'].items():
            if not isinstance(v, dict):
                continue
            for k in range(4 if rule == 'metafold rule' else 3):
                nq = v['queries'] if k < 3 else v['metafold_queries']
                rows.append(f"scope40\t{rule}\t{lev[k]}\t{_MT.lab(p, 'scope40')}\t{nq}\t{v['mean'][k]:.4f}\t{v['weighted_mean'][k]:.4f}")
        for x in r['paired']:
            drows.append(f"scope40\t{rule}\t{x['level']}\t{_MT.lab(x['a'], 'scope40')}\t{_MT.lab(x['b'], 'scope40')}\t{x['queries']}\t{x['mean_diff']:+.4f}\t"
                         f"{x['query_ci'][0]:+.4f}\t{x['query_ci'][1]:+.4f}\t{x['group_ci'][0]:+.4f}\t{x['group_ci'][1]:+.4f}\t"
                         f"{x['weighted_diff']:+.4f}\t{x['weighted_ci'][0]:+.4f}\t{x['weighted_ci'][1]:+.4f}")
    for sn in ('h2', 'h1_domains', 'h1_chains'):
        f = EV / f'{sn}.json'
        if not f.exists():
            continue
        h = json.load(open(f))
        for p, v in h['programs'].items():
            if isinstance(v, dict):
                rows.append(f"{sn}\tmain (TA vs R2)\t-\t{_MT.lab(p, sn)}\t{v['queries']}\t{v['mean']:.4f}\t-")
        for x in h['paired']:
            drows.append(f"{sn}\tmain (TA vs R2)\t-\t{_MT.lab(x['a'], sn)}\t{_MT.lab(x['b'], sn)}\t{x['queries']}\t{x['mean_diff']:+.4f}\t"
                         f"{x['query_ci'][0]:+.4f}\t{x['query_ci'][1]:+.4f}\t{x['group_ci'][0]:+.4f}\t{x['group_ci'][1]:+.4f}\t-\t-\t-")
    v = R / 'report' / 'values'
    (v / 'tree_leaveout_v221.tsv').write_text(
        '# Leave-out test of the tree, ICARUS 2.21.0 (research/v221_release/leaveout_tree/REPORT.md): held-out queries, '
        'reduced database without them, tree rebuilt on it. Held-out subsets: not comparable with full-set numbers. '
        '"(derived rows)": --exhaustive rows of SCOPe40 and H1 domains built by derive_exhaustive.py. '
        'LoL-align H1: rows of its run against the full database (--max-seqs 2000), restricted.\n' + '\n'.join(rows) + '\n\n' + '\n'.join(drows) + '\n')
    print('\n'.join(rows))
    print('\n'.join(drows))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'intree':
        intree(sys.argv[2])
    elif cmd == 'validate':
        validate()
    elif cmd == 'score':
        score_scope40() if sys.argv[2] == 'scope40' else score_h(sys.argv[2])
    elif cmd == 'table':
        table()
