#!/usr/bin/env python3
"""fold -> metafold, from data/METAFOLDS_CATH_SCOP_MERGED_scop_repr.txt (Ghouzam et al., Bioinformatics 31:3782, 2015, 2.6).
Each line is `name | fold,fold,... | representant`. Membership is the fold list; the representant is only a label (on 10 lines it is
not one of the line's folds: lines 5, 9, 120, 121, 337-341, 408 of the file, apparently shifted by one, so it is not used).
A fold that is in no line is a metafold of its own (written as itself). No fold is in two lines.
Usage: make_metafold_map.py OUT.tsv      (columns: fold, metafold label = the first fold of the line, metafold name, folds in it)"""
import sys
import os
root = os.environ.get("ICARUS_BENCHMARK_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
src = os.environ.get("METAFOLDS", os.path.join(root, "data", "METAFOLDS_CATH_SCOP_MERGED_scop_repr.propellers.txt"))  # METAFOLDS=path: another version
seen, rows = {}, []
for i, l in enumerate(open(src)):
    if not l.strip():
        continue
    name, folds, rep = (x.strip() for x in l.rstrip("\n").split("|"))
    fs = list(dict.fromkeys(x.strip() for x in folds.split(",")))
    for f in fs:
        assert f not in seen, (f, i, seen[f])
        seen[f] = i
    rows.append((f"M{i}", name, fs))
with open(sys.argv[1], "w") as out:
    for label, name, fs in rows:
        for f in fs:
            out.write(f"{f}\t{label}\t{name}\t{len(fs)}\n")
print(len(rows), "metafolds,", len(seen), "folds")
