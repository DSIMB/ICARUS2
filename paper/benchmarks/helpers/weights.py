"""Query weights for the group-weighted evaluation of the SCOP benchmarks (SCOPe40, SCOP40 sample).

A SCOP benchmark over-represents some groups (the immunoglobulin fold, the Rossmann-like folds): a query of a crowded group
has many relatives to find, a query of a small one few, and the mean over queries mostly measures the crowded groups. Here
every GROUP of a level weighs the same: a query's weight at a level is 1 / (the number of counted queries in its group at
that level), so that the weights of a group add up to 1 and the weighted mean is the mean over groups of the mean over their
queries. The group of a level is the one the level is about:
    family -> the family, superfamily -> the superfamily, fold -> the fold, metafold -> the metafold
(Ghouzam et al. 2015; a fold in no metafold is a metafold of its own; make_metafold_map.py).
With these weights the sum of the weights of a level is the number of its groups, which is what recall divides by.

    weights.py QUERIES_RELATIVES_LEVELS_FILE   (library: query_weights(...); as a script it prints the group sizes)
"""
import os
import os
import sys
from collections import defaultdict
from pathlib import Path

R = Path(os.environ.get('ICARUS_BENCHMARK_ROOT', Path(__file__).resolve().parents[3]))
LOOKUP = R / 'data' / 'lolalign' / 'analysis_repo' / 'scop_lookup.fix.tsv'
# METAFOLDS=path: another version of the map (2026-11-06: ...propellers.txt, the beta propellers b.66-b.70 in one metafold)
METAFOLDS = Path(os.environ.get('METAFOLDS', R / 'data' / 'METAFOLDS_CATH_SCOP_MERGED_scop_repr.txt'))
LEVELS = ('family', 'superfamily', 'fold', 'metafold')


def sccs():
    return {l.split()[0]: l.split()[1] for l in open(LOOKUP)}


def metafold_of_fold():
    m = {}
    for i, l in enumerate(open(METAFOLDS)):
        if l.strip():
            for f in l.split('|')[1].split(','):
                m[f.strip()] = f'M{i}'
    return m


def group_of(level, s, mf=None):
    """The group of a domain with sccs `s` at `level`."""
    f = '.'.join(s.split('.')[:2])
    if level == 'family':
        return s
    if level == 'superfamily':
        return '.'.join(s.split('.')[:3])
    if level == 'fold':
        return f
    mf = mf if mf is not None else metafold_of_fold()
    return mf.get(f, f)


def query_weights(counted, lookup=None):
    """counted: {level: iterable of the queries counted at that level} -> {level: {query: weight}}, the weights of one
    group adding up to 1."""
    lookup = lookup or sccs()
    mf = metafold_of_fold()
    out = {}
    for level, qs in counted.items():
        size = defaultdict(int)
        for q in qs:
            size[group_of(level, lookup[q], mf)] += 1
        out[level] = {q: 1.0 / size[group_of(level, lookup[q], mf)] for q in qs}
    return out


def write_weight_file(path, counted, lookup=None):
    """query<TAB>wfam<TAB>wsfam<TAB>wfold<TAB>wmeta for every query counted at any level (0 where not counted), the file the
    awk scripts read (-v W=path)."""
    w = query_weights(counted, lookup)
    qs = sorted({q for l in w.values() for q in l})
    with open(path, 'w') as f:
        for q in qs:
            f.write(q + '\t' + '\t'.join(f"{w[l].get(q, 0.0):.10g}" for l in LEVELS) + '\n')
    return w


def cluster_boot(values, groups, draws=2000, seed=20261023):
    """Mean over groups of the group means (the weighted mean) and its 95 % interval by a two-stage bootstrap: the groups are
    drawn with replacement, then the queries of each drawn group. values, groups: one entry per query. (Vectorised: for every
    group a table of `draws` resampled means of its queries, then every draw picks groups and one table entry for each.)"""
    import numpy as np
    v = np.asarray(values, float)
    names = sorted(set(groups))
    gen = np.random.default_rng(seed)
    idx = {g: np.array([i for i, x in enumerate(groups) if x == g]) for g in names}
    point = float(np.mean([v[idx[g]].mean() for g in names]))
    M = np.empty((len(names), draws))
    for k, g in enumerate(names):
        x = v[idx[g]]
        M[k] = x[gen.integers(0, len(x), size=(draws, len(x)))].mean(axis=1)
    picks = gen.integers(0, len(names), size=(draws, len(names)))
    cols = gen.integers(0, draws, size=(draws, len(names)))
    boots = M[picks, cols].mean(axis=1)
    return point, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def cluster_boot_diff(a, b, groups, draws=2000, seed=20261023):
    """The same for the difference a - b of two per-query vectors (paired)."""
    import numpy as np
    return cluster_boot(np.asarray(a, float) - np.asarray(b, float), groups, draws, seed)


def counted_from_rocx(rocx):
    import csv
    rows = list(csv.DictReader(open(rocx), delimiter='\t'))
    return {level: [r['NAME'] for r in rows if r[col] != 'NA']
            for level, col in (('family', 'FAM'), ('superfamily', 'SFAM'), ('fold', 'FOLD'), ('metafold', 'META'))}


if __name__ == '__main__':
    import csv
    if sys.argv[1] == '--write':            # weights.py --write NAME.rocx OUT.tsv [--ones]: the file the awk script reads
        counted = counted_from_rocx(sys.argv[2])
        if '--ones' in sys.argv:            # every weight 1: the unweighted evaluation (a check of the weighted code path)
            qs = sorted({q for l in counted.values() for q in l})
            with open(sys.argv[3], 'w') as f:
                for q in qs:
                    f.write(q + '\t' + '\t'.join('1' if q in set(counted[l]) else '0' for l in LEVELS) + '\n')
        else:
            write_weight_file(sys.argv[3], counted)
        sys.exit(0)
    look = sccs()
    counted = {}
    base = Path(sys.argv[1])           # a .rocx of the metafold scoring: the queries counted at each level
    rows = list(csv.DictReader(open(base), delimiter='\t'))
    for level, col in (('family', 'FAM'), ('superfamily', 'SFAM'), ('fold', 'FOLD'), ('metafold', 'META')):
        counted[level] = [r['NAME'] for r in rows if r[col] != 'NA']
    w = query_weights(counted, look)
    mf = metafold_of_fold()
    for level in LEVELS:
        size = defaultdict(int)
        for q in counted[level]:
            size[group_of(level, look[q], mf)] += 1
        top = sorted(size.items(), key=lambda kv: -kv[1])[:5]
        print(f'{level:12s} {len(counted[level]):5d} queries in {len(size):4d} groups; largest groups: {top}')
