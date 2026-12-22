#!/usr/bin/env python3
"""Sets whose queries are said to be outside the target database (report: AlphaFold search Part B, 99,204 models;
Swiss-Prot, 99 queries against the 546,223 models and the 99,204 labelled ones): check by identifiers (the query's
name, and its UniProt accession, in the database / tree) and by near identity in the recorded search rows
(copy: seq_id >= 0.95 and n_core >= 0.90 x len_q; also counted apart: tm_rigid_max >= 0.95; target != query).
Out: data/v221_bench/leaveout_tree/external/external_check.json"""
import json
import re
import os
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(os.environ.get('ICARUS_BENCHMARK_ROOT', Path(__file__).resolve().parents[3]))
D = R / 'data'
OUT = D / 'v221_bench' / 'leaveout_tree' / 'external'


def acc(n):
    n = n.split('/')[-1]
    m = re.match(r'AF-([A-Z0-9]+)-F\d+', n)
    if m:
        return m.group(1)
    return n.split('_')[0]


def near(path, cols, queries):
    use = ['query', 'target', 'len_q', 'len_t', 'tm_rigid_max', 'seq_id', 'n_core']
    parts = []
    for d in pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, chunksize=3_000_000,
                         usecols=lambda c: c in use):
        d = d[(d['query'] != d['target']) & d['query'].isin(queries)]
        for c in ('len_q', 'len_t', 'tm_rigid_max', 'seq_id', 'n_core'):
            if c in d:
                d[c] = pd.to_numeric(d[c], errors='coerce')
        d['copy'] = (d['seq_id'] >= 0.95) & (d['n_core'] >= 0.90 * d['len_q'])
        d['tm95'] = d['tm_rigid_max'] >= 0.95
        parts.append(d[d['copy'] | d['tm95']])
    x = pd.concat(parts)
    return x


def summ(x, prefix):
    return {f'{prefix}_rows_copy': int(x['copy'].sum()), f'{prefix}_queries_with_copy': int(x[x['copy']]['query'].nunique()),
            f'{prefix}_rows_tm95': int(x['tm95'].sum()), f'{prefix}_queries_with_tm95': int(x[x['tm95']]['query'].nunique()),
            f'{prefix}_copy_examples': x[x['copy']].sort_values('seq_id', ascending=False).head(15).to_dict('records')}


out = {}
# ---- Part B: 200 domain queries, 99,204 whole models; tree = data/final_2161 partB build (2.16.1)
lab = np.load(D / 'evalue/next/partB/labels.npz', allow_pickle=True)
pq = [str(x) for x in lab['queries']]
pt = [str(x) for x in lab['targets']]
ptacc = {acc(t) for t in pt}
r = {'queries': len(pq), 'targets': len(pt),
     'query_name_in_targets': sum(q in set(pt) for q in pq),
     'query_accession_in_targets': sorted(q for q in pq if acc(q) in ptacc)}
rows = D / 'report_2026-11/runs/v2100/out/partB.tsv'
x = near(rows, None, set(pq))
r['rows_file'] = str(rows)
r['queries_in_rows'] = int(pd.read_csv(rows, sep='\t', usecols=['query'], dtype=str)['query'].isin(set(pq)).groupby(pd.read_csv(rows, sep='\t', usecols=['query'], dtype=str)['query']).any().sum())
r.update(summ(x, 'rows'))
out['partB'] = r
# ---- Swiss-Prot: 99 whole-model queries; 546,223 database (2.21.0 rows) and 99,204 labelled models
tl_p = D / 'report_2026-11/runs/comp/work/swissprot/targets.list'
tl = [l.strip().split('/')[-1].replace('.pdb.gz', '') for l in open(tl_p)]
t99 = [l.strip().split('/')[-1].replace('.pdb.gz', '') for l in open(D / 'report_2026-11/runs/swissprot_full/targets.list')]
dq = pd.read_csv(D / 'v221_bench/icarus/swissprot/default.tsv', sep='\t', usecols=['query'], dtype=str)['query'].unique().tolist()
r = {'queries': len(dq), 'db546k': len(tl), 'db99k': len(t99),
     'query_name_in_546k': sum(q in set(tl) for q in dq), 'query_name_in_99k': sum(q in set(t99) for q in dq),
     'query_accession_in_546k': sum(acc(q) in {acc(t) for t in tl} for q in dq),
     'query_accession_in_99k': sum(acc(q) in {acc(t) for t in t99} for q in dq)}
r['query_names_not_in_546k'] = sorted(q for q in dq if q not in set(tl))
x = near(D / 'v221_bench/icarus/swissprot/default.tsv', None, set(dq))
r.update(summ(x, '546k_default_rows'))
r.update(summ(x[x['target'].isin(set(t99))], '99k_targets_in_546k_default_rows'))
out['swissprot'] = r
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'external_check.json').write_text(json.dumps(out, indent=1, default=str) + '\n')
for k, v in out.items():
    print(k, {a: (b if not isinstance(b, list) or len(b) < 8 else f'{len(b)} items') for a, b in v.items()})
