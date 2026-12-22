#!/usr/bin/env python3
"""Leave-out test of the tree (ICARUS 2.21.0): draw the held-out queries of each set and write the lists.

For each set the held-out queries are drawn at random (numpy default_rng, fixed seed below), stratified by group
(SCOPe40: the SCOP fold of the query, among the 3,566 counted queries; H sets: the first CATH key of the structure,
the group of the report's fold-group bootstrap). In each group of n members, floor(f*n) are taken, plus one more
with probability f*n - floor(f*n). The reduced database is the set's database WITHOUT the held-out structures.

Out (data/v221_bench/leaveout_tree/<set>/): heldout.list, reduced.list (structure paths, in the order of the set's
all.list), heldout.names, draw.json (seed, fraction, counts).
"""
import json
from collections import defaultdict
import os
from pathlib import Path

import numpy as np

R = Path(os.environ.get('ICARUS_BENCHMARK_ROOT', Path(__file__).resolve().parents[3]))
IC = R / 'data' / 'v221_bench' / 'icarus'
OUT = R / 'data' / 'v221_bench' / 'leaveout_tree'
SEED = 20261130
FRACTION = {'scope40': 0.20, 'h2': 0.15, 'h1_domains': 0.15, 'h1_chains': 0.25}


def base(p):
    n = p.rstrip('/').split('/')[-1]
    for s in ('.gz', '.pdb', '.cif'):
        if n.endswith(s):
            n = n[:-len(s)]
    return n


def stratified(groups, f, rng):
    by = defaultdict(list)
    for name, g in groups.items():
        by[g].append(name)
    pick = []
    for g in sorted(by):
        m = sorted(by[g])
        rng.shuffle(m)
        k = int(np.floor(f * len(m)))
        if rng.random() < f * len(m) - k:
            k += 1
        pick += m[:k]
    return set(pick)


def write(set_name, all_paths, held, f, groups, extra):
    d = OUT / set_name
    d.mkdir(parents=True, exist_ok=True)
    hp = [p for p in all_paths if base(p) in held]
    rp = [p for p in all_paths if base(p) not in held]
    assert len(hp) == len(held), (set_name, len(hp), len(held))
    (d / 'heldout.list').write_text(''.join(p + '\n' for p in hp))
    (d / 'reduced.list').write_text(''.join(p + '\n' for p in rp))
    (d / 'heldout.names').write_text(''.join(base(p) + '\n' for p in hp))
    info = dict(set=set_name, seed=SEED, fraction=f, structures=len(all_paths), heldout=len(hp), reduced=len(rp),
                groups=len(set(groups.values())), groups_with_heldout=len({groups[x] for x in held}), **extra)
    (d / 'draw.json').write_text(json.dumps(info, indent=1) + '\n')
    print(info)


def main():
    rng = np.random.default_rng(SEED)
    # SCOPe40: the 3,566 counted queries, stratified by SCOP fold
    look = {l.split()[0]: l.split()[1] for l in open(R / 'data/lolalign/analysis_repo/scop_lookup.fix.tsv')}
    qs = [l.strip() for l in open(R / 'data/lolalign/scope40/queries.txt') if l.strip()]
    groups = {q: '.'.join(look[q].split('.')[:2]) for q in qs}
    held = stratified(groups, FRACTION['scope40'], rng)
    allp = [l.strip() for l in open(IC / 'scope40/all.list') if l.strip()]
    write('scope40', allp, held, FRACTION['scope40'], groups, {'pool': 'the 3,566 counted queries', 'group': 'SCOP fold'})
    # H sets: every structure, stratified by the first CATH key
    for s in ('h2', 'h1_domains', 'h1_chains'):
        z = np.load(R / f'data/evalue/probtest/labels_{s}.npz', allow_pickle=True)
        names = [str(x) for x in z['names']]
        keys = json.loads(str(z['keys']))
        groups = {n: (k[0] if k else 'none') for n, k in zip(names, keys)}
        held = stratified(groups, FRACTION[s], rng)
        allp = [l.strip() for l in open(IC / s / 'all.list') if l.strip()]
        assert sorted(base(p) for p in allp) == sorted(names), s
        write(s, allp, held, FRACTION[s], groups, {'pool': 'every structure of the set', 'group': 'first CATH key'})


if __name__ == '__main__':
    main()
