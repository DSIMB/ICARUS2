#!/usr/bin/env python3
"""Markdown tables of the leave-out test from data/v221_bench/leaveout_tree/eval/*.json (pasted into REPORT.md)."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


from labels import DERIVED, lab  # noqa: E402


EV = Path(os.environ.get('ICARUS_BENCHMARK_ROOT', Path(__file__).resolve().parents[3])) / 'data' / 'v221_bench' / 'leaveout_tree' / 'eval'
ORDER = ['ICARUS default', 'ICARUS --exhaustive', 'default + tree, query outside the tree',
         '--exhaustive + tree, query outside the tree', 'default + tree, query in the tree',
         '--exhaustive + tree, query in the tree', 'old run: default (report rows)',
         'old run: default + tree (report rows)', 'old run: --exhaustive + tree (report rows)',
         'LoL-align', 'LoL-align (probability)']


def f(x):
    return f'{x:.4f}'


def ci(x, k):
    return f"{x['mean_diff']:+.4f} [{x[k][0]:+.4f}, {x[k][1]:+.4f}]"


print('### H sets (main reading, TA relatives vs R2 look-alikes)\n')
hs = [s for s in ('h2', 'h1_domains', 'h1_chains') if (EV / f'{s}.json').exists()]
H = {s: json.load(open(EV / f'{s}.json')) for s in hs}
print('| arm | ' + ' | '.join(f"{s} (Q = {H[s]['counted_queries']})" for s in hs) + ' |')
print('|---|' + '---|' * len(hs))
for a in ORDER:
    if any(a in H[s]['programs'] for s in hs):
        print(f'| {lab(a)} | ' + ' | '.join((f(H[s]['programs'][a]['mean']) + (' †' if s in DERIVED and '--exhaustive' in a and not a.startswith('old run') else '')) if isinstance(H[s]['programs'].get(a), dict) else '—' for s in hs) + ' |')
print('\n† H1 domains `--exhaustive` rows derived (derive_exhaustive.py: report rows restricted, tree recomputed in the reduced tree); H2 and H1 chains `--exhaustive` are real runs.\n')
print('\nPaired differences (a − b), mean [95 % interval over query draws] / [over fold-group draws]:\n')
print('| a − b | ' + ' | '.join(hs) + ' |')
print('|---|' + '---|' * len(hs))
pairs = []
for s in hs:
    for x in H[s]['paired']:
        if (x['a'], x['b']) not in pairs:
            pairs.append((x['a'], x['b']))
for a, b in pairs:
    cells = []
    for s in hs:
        m = [x for x in H[s]['paired'] if x['a'] == a and x['b'] == b]
        cells.append(f"{ci(m[0], 'query_ci')} / [{m[0]['group_ci'][0]:+.4f}, {m[0]['group_ci'][1]:+.4f}]" if m else '—')
    print(f'| {lab(a)} − {lab(b)} | ' + ' | '.join(cells) + ' |')

if (EV / 'scope40.json').exists():
    S = json.load(open(EV / 'scope40.json'))
    for rule, r in S['rules'].items():
        nl = 4 if rule == 'metafold rule' else 3
        lev = ('family', 'superfamily', 'fold', 'metafold')[:nl]
        print(f"\n### SCOPe40, {rule} (counted queries {r['counted_queries']}; per query, and group-weighted)\n")
        print('| arm | ' + ' | '.join(lev) + ' | weighted: ' + ' / '.join(lev) + ' |')
        print('|---|' + '---|' * (nl + 1))
        for a in ORDER:
            v = r['programs'].get(a)
            if isinstance(v, dict):
                print(f'| {lab(a, "scope40")} | ' + ' | '.join(f(v['mean'][k]) for k in range(nl)) + ' | ' + ' / '.join(f'{v["weighted_mean"][k]:.3f}' for k in range(nl)) + ' |')
        if rule == 'metafold rule':
            print(f"\n(metafold level over {r['programs']['ICARUS default']['metafold_queries']} queries)\n")
        print('\nPaired differences (a − b): mean [query draws] / [fold-group draws]; weighted difference [two-stage interval]:\n')
        print('| a − b | level | per query | weighted |')
        print('|---|---|---|---|')
        for x in r['paired']:
            print(f"| {lab(x['a'], 'scope40')} − {lab(x['b'], 'scope40')} | {x['level']} | {ci(x, 'query_ci')} / [{x['group_ci'][0]:+.4f}, {x['group_ci'][1]:+.4f}] | "
                  f"{x['weighted_diff']:+.4f} [{x['weighted_ci'][0]:+.4f}, {x['weighted_ci'][1]:+.4f}] |")
