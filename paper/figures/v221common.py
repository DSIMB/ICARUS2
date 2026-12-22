"""Shared helpers of the 2.21.0 redraw (paper/figures)."""
import os

import nmstyle as S

ROOT = S.ROOT


def asset_dir(rel_path):
    """Locate a pre-rendered asset directory (e.g. 'fig1_build', 'ed/examples_root_v221')
    across ICARUS_FIG_OUT, paper/figures, or ICARUS_BENCHMARK_ROOT."""
    cands = [
        os.path.join(S.OUT, rel_path),
        os.path.join(S.HERE, rel_path),
        os.path.join(S.ROOT, "paper", "nature_methods", "figures_v221", "src", rel_path),
        os.path.join(S.ROOT, "paper", "nature_methods", "figures_v221", rel_path),
        os.path.join(S.ROOT, "figures", rel_path),
        os.path.join(S.ROOT, rel_path),
    ]
    for c in cands:
        if os.path.isdir(c):
            return c
    return os.path.join(S.HERE, rel_path)


def asset_file(rel_dir, filename):
    """Locate an individual asset file (e.g. TSV generated locally alongside pre-rendered PNGs)."""
    cands = [
        os.path.join(S.OUT, rel_dir, filename),
        os.path.join(S.HERE, rel_dir, filename),
        os.path.join(S.ROOT, "paper", "nature_methods", "figures_v221", "src", rel_dir, filename),
        os.path.join(S.ROOT, "paper", "nature_methods", "figures_v221", rel_dir, filename),
        os.path.join(S.ROOT, "figures", rel_dir, filename),
        os.path.join(S.ROOT, rel_dir, filename),
    ]
    for c in cands:
        if os.path.isfile(c):
            return c
    return os.path.join(S.HERE, rel_dir, filename)



def rel(p):
    import re
    out = []
    for x in str(p).split(";"):
        if os.path.isabs(x):
            if x.startswith(S.OUT + os.sep):
                out.append(os.path.relpath(x, S.OUT))
            else:
                r = os.path.relpath(x, ROOT)
                if r.startswith("../../icarus2_results_v5/"):
                    r = "data/" + r[len("../../"):]
                r = re.sub(r"/(M_tm)_[A-Za-z0-9]+/", r"/\1/", r)
                out.append(r)
        else:
            out.append(re.sub(r"/(M_tm)_[A-Za-z0-9]+/", r"/\1/", x))
    return ";".join(out)


def write_values(name, rows):
    """rows: (panel, series, value, low, high, source_path, source_key)."""
    path = os.path.join(S.OUT, name + "_values.tsv")
    with open(path, "w") as f:
        f.write("panel\tseries\tvalue\tlow\thigh\tsource_path\tsource_key\n")
        for r in rows:
            r = list(r)
            r[5] = rel(r[5])
            f.write("\t".join("" if x is None else str(x) for x in r) + "\n")
    print("wrote", path, len(rows), "rows")


def precise_two(v, group, key, prog_row):
    """Full-precision mean (%) of one row of data/v221_rerun/two_structures/values_v221.tsv (dict v keyed by
    (group, set, program)), recomputed from the per-pair file of its 'source' column; None where the aggregation is
    not a plain one. Same rules as fig2_pairwise.precise(). Returns (value, source, rule)."""
    import csv
    from fractions import Fraction
    num = lambda x: Fraction(x) if x not in ("", "NA", None) else Fraction(0)  # noqa: E731
    r = v.get((group, key, prog_row))
    if r is None or ";" in r["source"]:
        return None
    col = "native_ref_agreement" if r["scoring"] == "own pairs" else "ref_agreement"
    rows = list(csv.DictReader(open(r["source"]), delimiter="\t"))
    if col not in rows[0]:
        return None
    if group == "standard" and key == "RIPC":
        rows = [x for x in rows if x["ref_pairs"] not in ("", "0", "NA")]
        m, rule = sum(num(x[col]) for x in rows) / len(rows), "mean of %s x 100 over the %d pairs with ref_pairs > 0"
    elif group == "standard":
        m, rule = sum(num(x[col]) for x in rows) / len(rows), "mean of %s x 100 over all %d pairs (NA = 0)"
    elif key == "BAliBASE 8":
        fam = {}
        for x in rows:
            fam.setdefault(x["query"][:4], []).append(num(x[col]))
        m = sum(sum(a) / len(a) for a in fam.values()) / len(fam)
        rule = "mean over the 5 families (query[:4]) of the family mean of %s x 100; %d pairs"
    else:
        return None
    m = float(m * 100)
    if abs(m - float(r["mean_pct"])) > 0.005 + 1e-9:
        raise SystemExit("precise mean %.6f disagrees with table %s for %s/%s" % (m, r["mean_pct"], key, prog_row))
    return m, r["source"], rule % (col, len(rows))
