#!/usr/bin/env python3
"""Fallback, used only where the --exhaustive search of the held-out queries against the reduced database was not run:
the --exhaustive rows of the report (full database, ICARUS 2.21.0, data/v221_bench/icarus/SET/exhaustive_tree.tsv)
restricted to (held-out query, reduced-database target) pairs (H sets: both orientations, each unordered pair being
stored once), with the column tree computed by the Python port of Tree::place (apply_tree_and_evalue.py) in the
REDUCED tree (the query outside it). Valid because prob_logodds of a pair does not depend on the database: on H1
chains the 752,991 pairs of the real leave-out --exhaustive run equal the report's rows exactly (compare_exhaustive.py),
and the port equals the binary's column tree to the printed 0.001 (intree_check.json of every set).
Out: data/v221_bench/leaveout_tree/SET/exhaustive_tree.derived.tsv (query, target, prob_logodds, tree)."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = Path(os.environ.get('ICARUS_BENCHMARK_ROOT', HERE.parents[2]))
sys.path.insert(0, str(HERE.parent))
import apply_tree_and_evalue as AT  # noqa: E402

s = sys.argv[1]
d = R / 'data/v221_bench/leaveout_tree' / s
held = set(l.strip() for l in open(d / 'heldout.names') if l.strip())
red = AT.Tree(AT.load_ict(d / 'reduced.ict'))
rs = set(red.names)
parts = []
for c in pd.read_csv(R / 'data/v221_bench/icarus' / s / 'exhaustive_tree.tsv', sep='\t', usecols=['query', 'target', 'prob_logodds'],
                     dtype={'query': str, 'target': str, 'prob_logodds': str}, chunksize=4_000_000):
    c['query'] = c['query'].str.replace(r'\.pdb$', '', regex=True)
    c['target'] = c['target'].str.replace(r'\.pdb$', '', regex=True)
    parts.append(c[c['query'].isin(held) & c['target'].isin(rs)])
    if s != 'scope40':
        b = c[c['target'].isin(held) & c['query'].isin(rs)].rename(columns={'query': 'target', 'target': 'query'})
        parts.append(b[['query', 'target', 'prob_logodds']])
df = pd.concat(parts).drop_duplicates(['query', 'target']).sort_values(['query', 'target'], kind='mergesort').reset_index(drop=True)
lo = pd.to_numeric(df['prob_logodds'].replace({'NA': np.nan}), errors='coerce').to_numpy()
tree = np.full(len(df), np.nan)
q = df['query'].to_numpy()
ti = np.array([red.idx[t] for t in df['target']])
st = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
en = np.r_[st[1:], len(df)]
for a, b in zip(st, en):
    v = lo[a:b]
    ok = np.isfinite(v)
    if not ok.any():
        continue
    sc = np.full(red.n, min(v[ok].min(), red.floor))
    sc[ti[a:b][ok]] = v[ok]
    _, t = red.place(sc)
    tree[a:b] = np.where(ok, 0.5 * (v + t[ti[a:b]]), v)
df['tree'] = [('NA' if not np.isfinite(x) else f'{x:.3f}') for x in tree]
df.to_csv(d / 'exhaustive_tree.derived.tsv', sep='\t', index=False)
print(s, 'rows', len(df), 'queries', len(st), 'expected', len(held) * len(rs))
