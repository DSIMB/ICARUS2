#!/usr/bin/env python3
"""Check: the --exhaustive prob_logodds of a pair (held-out query, reduced target) against the same pair in the report's
--exhaustive rows (full database; H sets store each unordered pair once, so both orientations are looked up).
Out: data/v221_bench/leaveout_tree/SET/compare_exhaustive.json"""
import json
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(os.environ.get('ICARUS_BENCHMARK_ROOT', Path(__file__).resolve().parents[3])) / 'data' / 'v221_bench'
s = sys.argv[1]
d = R / 'leaveout_tree' / s
held = set(l.strip() for l in open(d / 'heldout.names') if l.strip())
new = pd.read_csv(d / 'exhaustive_tree.tsv', sep='\t', usecols=['query', 'target', 'prob_logodds'], dtype={'query': str, 'target': str})
new = new.set_index(['query', 'target'])['prob_logodds']
parts = []
for c in pd.read_csv(R / 'icarus' / s / 'exhaustive_tree.tsv', sep='\t', usecols=['query', 'target', 'prob_logodds'],
                     dtype={'query': str, 'target': str}, chunksize=4_000_000):
    a = c[c['query'].isin(held) & ~c['target'].isin(held)]
    b = c[c['target'].isin(held) & ~c['query'].isin(held)].rename(columns={'query': 'target', 'target': 'query'})
    parts += [a, b]
old = pd.concat(parts).drop_duplicates(['query', 'target']).set_index(['query', 'target'])['prob_logodds']
j = pd.concat([new.rename('new'), old.rename('old')], axis=1, join='inner')
diff = (j['new'] - j['old']).abs()
out = {'set': s, 'new_pairs': int(len(new)), 'old_pairs_matched': int(len(j)), 'max_abs_diff': float(diff.max()),
       'pairs_diff_gt_0.0015': int((diff > 0.0015).sum()), 'mean_abs_diff': float(diff.mean())}
(d / 'compare_exhaustive.json').write_text(json.dumps(out, indent=1) + '\n')
print(out)
