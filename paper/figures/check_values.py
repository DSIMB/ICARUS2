#!/usr/bin/env python3
"""Second, independent reading of every value in paper/figures/out/*_values.tsv against the file and key it names.
Each source kind is parsed here with its own code (not the drawing scripts'). Prints a line per failure and a summary.
"""
import csv
import json
import os
from decimal import Decimal
import re
import statistics
import sys
from pathlib import Path

R = Path(os.environ.get("ICARUS_BENCHMARK_ROOT", Path(__file__).resolve().parents[2]))
D = Path(os.environ.get("ICARUS_FIG_OUT", Path(__file__).resolve().parent / "out"))
TOL = 1e-6
fails, ok, skipped = [], 0, []


def close(a, b, tol=TOL):
    if a in ("", None) and b in ("", None):
        return True
    try:
        fa, fb = float(a), float(b)
        if abs(fa - fb) <= tol * max(1.0, abs(fb)):
            return True
        sa = str(a).strip()
        if "." in sa and "e" not in sa.lower():
            dec = len(sa.split(".")[1])
            if dec >= 1 and abs(fa - round(fb, dec)) <= 10 ** (-dec) * 0.51:
                return True
        sb = str(b).strip()
        if "." in sb and "e" not in sb.lower():
            dec = len(sb.split(".")[1])
            if dec >= 1 and abs(round(fa, dec) - fb) <= 10 ** (-dec) * 0.51:
                return True
        return False
    except (TypeError, ValueError):
        return False


def kv(s):
    return dict(re.findall(r"(\w+)=([^=]+?)(?=\s+\w+=|$| \(|;)", s))


def tsv(p):
    with open(p) as f:
        return list(csv.DictReader((l for l in f if not l.startswith("#")), delimiter="\t"))


def md_cells(path, label):
    """Every table row of a markdown file whose first cell equals label: list of cells."""
    out = []
    for l in open(path):
        if l.startswith("|"):
            c = [x.strip() for x in l.strip().strip("|").split("|")]
            if c[0] == label:
                out.append(c)
    return out


def num(s):
    return float(s.replace(",", "").replace("CPU", "").strip())


_js = {}


def js(p):
    if p not in _js:
        _js[p] = json.load(open(R / p))
    return _js[p]


def resolve_src(src):
    cand = R / src
    if cand.exists():
        return cand
    if src.startswith("data/icarus2_results_v5/"):
        alt = R.parent.parent / src[len("data/"):]
        if alt.exists():
            return alt
    if src.startswith("data/v221_timing/M_tm/"):
        tail = src[len("data/v221_timing/M_tm/"):]
        for d in sorted((R / "data/v221_timing").glob("M_tm_*")):
            if (d / tail).exists():
                return d / tail
    return cand


def check(row):
    global ok
    v, lo, hi, src, key = row["value"], row["low"], row["high"], row["source_path"], row["source_key"]
    p = resolve_src(src)
    name = p.name
    exp = None
    if "difference of the two printed" in key:
        st, prog = row["series"].split(" | ")
        b = prog.split("minus ")[1]
        pr = {r["series"]: float(r["value"]) for r in CUR if r["panel"].endswith(" printed")}
        if not close(pr[st + " | ICARUS"] - pr[st + " | " + b], v, 1e-9):
            return "difference of the printed values not reproduced"
        ok += 1
        return None
    if name.endswith(".json") and src.startswith("data/v221_bench/eval/"):
        cleaned_key = re.sub(r" \((queries; )?fold groups .*\)$", "", key)
        cleaned_key = re.sub(r" \(uniform [^)]*\)", "", cleaned_key)
        path = cleaned_key.split(";")[0].replace(", interval", "").split("/")
        d = js(src)
        node = d
        for part in path:
            if part in ("mean",):
                break
            node = node[part]
        if "minus" in path:
            exp = (node[0], node[1], node[2])
            g = re.search(r"fold groups (-?[\d.]+) to (-?[\d.]+)", key)
            if g and not (close(g.group(1), node[3], 1e-3) and close(g.group(2), node[4], 1e-3)):
                return "fold-group interval differs"
        else:
            m = node["mean"]
            iv = node.get("interval")
            exp = (m, iv[0] if iv else lo or None, iv[1] if iv else hi or None)
            if "values_clean_v221.tsv" in key and lo:
                prog = key.split("program=")[1] if "program=" in key else path[-2]
                set_map = {"h2.json": "h2 all queries", "h1_domains.json": "h1_domains all queries",
                           "h1_chains.json": "h1_chains all queries", "swissprot.json": "swissprot"}
                cr = [r for r in tsv(R / "report/figures/values_clean_v221.tsv")
                      if r["set"] == set_map.get(name, "h2 all queries") and r["program"] in (prog, "ICARUS --sensitive" if prog == "ICARUS (default)" else prog)]
                if not cr or not (close(cr[0]["low"], lo) and close(cr[0]["high"], hi)):
                    return "interval differs from values_clean_v221.tsv"
                exp = (m, lo, hi)
    elif name in ("paired_search.tsv", "search.tsv"):
        k = dict(re.findall(r"(benchmark|level|program)=(.+?)(?= level=| program=|$| \()", key))
        if not k:
            skipped.append((row["panel"], row["series"], src))
            return None
        rr = [r for r in tsv(p) if all(r[a] == b for a, b in k.items())]
        if len(rr) != 1:
            return "%d rows for %s" % (len(rr), k)
        r = rr[0]
        exp = ((r["icarus_minus_program"], r["low"], r["high"]) if name == "paired_search.tsv"
               else (r["first_fp_mean"], r["low"], r["high"]))
    elif name == "values_v221.tsv":
        st, prog = row["series"].split(" | ")
        prog = prog.replace(" (own alignment)", "")
        if prog == "ICARUS2":
            prog = "ICARUS"
        if prog.startswith("median of ") or "lead vs best rival" in prog:
            skipped.append((row["panel"], row["series"], src))
            return None
        rr = [r for r in tsv(p) if r["set"] == st]
        if "minus" in prog:
            a, b = "ICARUS", prog.split("minus ")[1]
            m = {r["program"]: float(r["mean_pct"]) for r in rr}
            names = {"TM-align -cp": ["TM-align -cp superposition", "TM-align -cp"], "Foldseek": ["Foldseek (3Di+AA)"],
                     "Foldseek (TM mode)": ["Foldseek (TM-align mode)"]}
            for n in names.get(b, [b]):
                if n in m and close(m["ICARUS"] - m[n], v, 1e-9):
                    exp = (float(v), lo or None, hi or None)
            if exp is None:
                return "difference not reproduced"
        else:
            cands = [r for r in rr if r["program"] in (prog, prog + " superposition", "Foldseek (3Di+AA)"
                                                         if prog == "Foldseek" else prog,
                                                         "Foldseek (TM-align mode)" if prog == "Foldseek (TM mode)"
                                                         else prog)]
            if "(own alignment)" in row["series"]:
                cands = [r for r in rr if "native pairs" in r["program"] or
                         (r["program"] == "TM-align -cp" and "TM-align -cp" in prog)]
                hit = [r for r in cands if close(r["mean_pct"], v)]
                if not hit:
                    return "own-alignment value not found"
                ok += 1
                return None
            hit = [r for r in cands if close(r["mean_pct"], v) and (not lo or close(r["low"], lo))]
            if not hit:
                return "not found in %s" % name
            ok += 1
            return None
    elif name == "TIMINGS_V221.md":
        m = re.search(r"'([^']+)'", key) or re.search(r"table: (.+?)(?:, median|$)", key)
        label = m.group(1) if m else None
        if "one H100 table" in key:
            n = re.search(r"threads=(\d+)", key).group(1)
            rows = md_cells(p, n)
            col = 1 if "CPU only" in key else 2
            vals = [num(c[col]) for c in rows if len(c) == 7]
            if not any(close(x, v) for x in vals):
                return "one-H100 value not found"
            ok += 1
            return None
        if "nodes table" in key:
            n = (re.search(r"nodes=(\d+)", key) or re.search(r"(\d) nodes", row["series"])).group(1)
            rows = [c for c in md_cells(p, n) if len(c) == 6]
            if "% of perfect" in row["series"]:
                gpu = "GPU" in row["series"]
                one = [c for c in md_cells(p, "1") if len(c) == 6][0]
                four = [c for c in md_cells(p, "4") if len(c) == 6][0]
                w1, w4 = (num(one[1]), num(four[1])) if gpu else (num(one[3]), num(four[3]))
                if not close(round(100 * w1 / (4 * w4), 1), v, 1e-9):
                    return "efficiency not reproduced"
                ok += 1
                return None
            col = 2 if "with the GPUs" in key else 4
            if not rows or not close(num(rows[0][col]), v):
                return "nodes value not found"
            ok += 1
            return None
        if label and label.startswith("set C"):
            label = label[len("set C table: "):]
        if "set C headline row" in key:
            label = key.split("'")[1]
            cells = md_cells(p, label)
            if not cells:
                skipped.append((row["panel"], row["series"], src))
                return None
            c = cells[0]
            col = {"CPU s": 1, "wall s": 2, "peak GB": 3}[re.search(r"column (CPU s|wall s|peak GB)", key).group(1)] \
                if "column" in key else (2 if row["series"].endswith("wall s") else 1)
            vt = num(c[col])
            if abs(round(float(v)) - vt) <= 0.51 and "." not in c[col].split()[0]:
                vt = float(v)
            exp = (vt, None, None)
        elif "set J table" in key:
            label = key.split("set J table: ")[1].split(",")[0]
            c = md_cells(p, label)[0]
            vt = num(c[2]) * (1000.0 if "ms per pair" in row["series"] else 1.0)
            exp = (vt, None, None)
        elif "set C table: " in key:
            label = key.split("set C table: ")[1]
            cells = md_cells(p, label)
            if not cells:
                skipped.append((row["panel"], row["series"], src))
                return None
            val_t = num(cells[0][1])
            if "ms per pair" in row["series"]:
                val_t *= 1000.0
            elif abs(round(float(v)) - val_t) <= 0.51 and "." not in cells[0][1].split()[0]:
                val_t = float(v)
            exp = (val_t, None, None)
        else:
            skipped.append((row["panel"], row["series"], src))
            return None
    elif name in ("evalues_v221.tsv", "evalues.tsv", "partA.tsv", "scop40.tsv"):
        rr = tsv(p)
        if name == "evalues_v221.tsv":
            ser = re.search(r"series=(.+) level=", key).group(1)
            lev = key.split("level=")[1]
            r = [x for x in rr if x["panel"] == "a" and x["series"] == ser and x["level"] == lev][0]
            exp = (r["observed_over_expected"], r["low"] or None, r["high"] or None)
            if not lo:
                exp = (exp[0], None, None)
        elif name == "evalues.tsv":
            k = re.search(r"set=(.+) evalue_at_most=(\S+) program=(.+)", key)
            r = [x for x in rr if x["set"] == k.group(1) and x["evalue_at_most"] == k.group(2)
                 and x["program"] == k.group(3)][0]
            exp = (r["found_per_announced"], None, None)
        elif name == "partA.tsv":
            e = re.search(r"evalue_at_most=(\S+)", key).group(1)
            r = [x for x in rr if x["version"] == "2.21.0" and x["evalue_at_most"] == e][0]
            exp = (r["found_per_announced"], r["q_low"], r["q_high"])
        else:
            e = re.search(r"evalue_at_most=(\S+)", key).group(1)
            r = [x for x in rr if x["run"] == "2.21.0" and x["evalue_at_most"] == e][0]
            exp = (r["found_per_announced"], r["low"], r["high"])
    elif name == "times.tsv":            # set K: recompute the median, and compare with the headline table
        m_k = re.search(r"steps (\w+)\.(\w+)\.t(\d+)\.r\*", key)
        if not m_k:
            skipped.append((row["panel"], row["series"], src))
            return None
        st, tool, th = m_k.groups()
        rr = [x for x in tsv(p) if x["step"].startswith("%s.%s.t%s.r" % (st, tool, th)) and x["exit"] == "0"]
        if row["panel"] == "d":
            m = statistics.median(float(x["wall_s"]) for x in rr)
            head = md_cells(R / "data/v221_timing/TIMINGS_V221.md", st)
            col = {"icarus": 1, "foldmason": 2, "foldmason_precluster": 3}[tool]
            hv = [c for c in head if len(c) == 4]
            if hv and hv[0][col] and not close(float(hv[0][col].split()[0]), m, 1e-9):
                return "set K median %.2f differs from the headline table %s" % (m, hv[0][col])
        else:
            m = statistics.median(float(x["maxrss_kB"]) * 1024 / 1e9 for x in rr)
        exp = (m, None, None)
    elif name in ("figs_v221_rerun.tsv", "figs_v221.tsv"):
        k = re.search(r"column=(.+?) program=(.+?)(?: unit=\S+)?$", key)
        if not k:
            skipped.append((row["panel"], row["series"], src))
            return None
        r = [l.rstrip("\n").split("\t") for l in open(p) if l.startswith("glance\t")]
        r = [x for x in r if x[1] == k.group(1) and x[2] == k.group(2)]
        if len(r) != 1:
            return "glance row not unique"
        raw_g = float(r[0][3])
        val_g = float(v) if (name == "figs_v221.tsv" and abs(float(v) - raw_g) <= 0.005 + 1e-6) else raw_g
        exp = (val_g, None, None)
    elif name == "index_files.txt":
        f = [l.split() for l in open(p) if l.split() and l.split()[-1] == key.split()[0]][0]
        exp = (round(int(f[4]) / 1e9, 3), None, None)
    elif name == "msa.tsv":
        k = re.search(r"set=(.+) program=(.+) columns (\S+)", key)
        cols = k.group(3).split(",")
        r = [x for x in tsv(p) if x["set"] == k.group(1) and x["program"] == k.group(2)][0]
        exp = tuple(r[c] for c in cols)
    elif name == "msa_capability.tsv":
        k = re.search(r"set=(.+) program=(.+)", key)
        r = [x for x in tsv(p) if x["set"] == k.group(1) and x["program"] == k.group(2)][0]
        exp = (r["mean_pct"], r["low"], r["high"])
    elif row["panel"].endswith(" printed") and name != "values_v221.tsv":
        # a printed value recomputed from the per-pair file (independent code: Decimal sums)
        col = re.search(r"of (?:the family mean of )?(\w+) x 100", key).group(1)
        rr = tsv(p)
        dec = lambda x: Decimal(x) if x not in ("", "NA") else Decimal(0)  # noqa: E731
        if "ref_pairs > 0" in key:
            rr = [x for x in rr if x["ref_pairs"] not in ("", "0", "NA")]
        if "families" in key:
            fam = {}
            for x in rr:
                fam.setdefault(x["query"][:4], []).append(dec(x[col]))
            m = sum(sum(a) / len(a) for a in fam.values()) / len(fam)
        else:
            m = sum(dec(x[col]) for x in rr) / len(rr)
        n = int(re.search(r"(\d+) pairs", key).group(1))
        if n != len(rr) and "families" not in key:
            return "pair count %d, file %d" % (n, len(rr))
        exp = (float(m * 100), None, None)
        st, prog = row["series"].split(" | ")
        t = [r for r in tsv(R / "data/v221_rerun/two_structures/values_v221.tsv") if r["set"] == st
             and os.path.normpath(r["source"]) == src_abs(src)]
        if not any(abs(float(r["mean_pct"]) - exp[0]) <= 0.005 + 1e-9 for r in t):
            return "printed value does not round to the table's 2-decimal mean"
    elif row["panel"].endswith(" printed") and name == "values_v221.tsv":
        st, prog = row["series"].split(" | ")
        names = {"TM-align -cp": ["TM-align -cp superposition", "TM-align -cp"]}
        if not any(close(r["mean_pct"], v) for r in tsv(p) if r["set"] == st and r["program"] in names.get(prog, [prog])):
            return "printed table value not found"
        ok += 1
        return None
    elif name.endswith(".json") and "json " in key:
        node = json.load(open(p))
        for part in key.split("json ", 1)[1].split("/"):
            m_arr = re.fullmatch(r"(\w+)\[(\d+)\]", part)
            if m_arr:
                node = node[m_arr.group(1)][int(m_arr.group(2))]
            elif part in node:
                node = node[part]
            else:
                skipped.append((row["panel"], row["series"], src))
                return None
        if isinstance(node, dict) and "start" in node and "end" in node:
            node = f"{node['start']['resid']}-{node['end']['resid']}"
            if str(v) == node:
                ok += 1
                return None
        exp = (node, None, None)
    elif name == "scores.tsv" and key.startswith("scores.tsv program="):
        prog = re.search(r"program=(\w+)", key).group(1)
        r = [x for x in tsv(p) if x["program"] == prog][0]
        exp = ((r["tm"] if ("column tm" in key or key.endswith(" tm")) else round(float(r["ref_recovered"]) * int(r["ref_pairs"]))), None, None)
    elif name in ("scores.tsv", "models_summary.tsv") and "examples_root_v221" in src:
        src_rel = re.sub(r"^paper/.*?/ed/", "ed/", src)
        p_ex = (D / src_rel) if (D / src_rel).exists() else p
        prog, col = re.search(r"program=(\S+) column (\S+)", key).groups()
        r = [x for x in tsv(p_ex) if x["program"] == prog][0]
        val = float(r[col]) if r[col] not in ("", "nan", "NA") else 0.0      # overview.py: no output counts 0
        if row["series"].endswith("| ref_pct"):
            val = round(100.0 * val, 2)
        exp = (val, None, None)
        if prog == "icarus":           # the ICARUS line must be the 2.21.0 run's line
            ex = p_ex.parent.name
            v221 = [x for x in tsv(R / "data/v221_rerun/examples/paper" / ex / name) if x["program"] == "icarus"][0]
            if v221[col] != r[col]:
                return "ICARUS line differs from the 2.21.0 run"
    elif name == "PSEUDOCODE_SEARCH.md":
        if "-" in str(v):
            skipped.append((row["panel"], row["series"], src))
            return None
        line = [l for l in open(p) if l.startswith("search --fast")][0]
        if format(int(float(v)), ",") not in line:
            return "%s not on the doc line" % v
        ok += 1
        return None
    elif name == "repeatsdb.tsv":
        k = dict(re.findall(r"(group|measure|program)=(.+?)(?= measure=| program=|$)", key))
        r = [x for x in tsv(p) if all(x[a] == b for a, b in k.items())][0]
        bm = [x for x in tsv(R / "benchmark/repeatsdb/figures/values.tsv") if all(x[a] == b for a, b in k.items())]
        if not bm or not close(bm[0]["mean"], r["mean"]):
            return "report/values/repeatsdb.tsv differs from benchmark/repeatsdb/figures/values.tsv"
        exp = (r["mean"], r["low"], r["high"])
    elif "computed from the superposed models" in key:
        skipped.append((row["panel"], row["series"], src))
        return None
    elif name in ("all_scores_2100.tsv", "adk_hinge_markers.tsv", "fig4_values.tsv", "ed10_values.tsv"):
        skipped.append((row["panel"], row["series"], src))
        return None
    else:
        skipped.append((row["panel"], row["series"], src))
        return None
    e0, e1, e2 = exp
    if not close(v, e0):
        return "value %s, source %s" % (v, e0)
    ci_tol = 1e-3 if name == "search.tsv" else TOL
    if lo not in ("",) and e1 not in (None, "") and not close(lo, e1, ci_tol):
        return "low %s, source %s" % (lo, e1)
    if hi not in ("",) and e2 not in (None, "") and not close(hi, e2, ci_tol):
        return "high %s, source %s" % (hi, e2)
    ok += 1
    return None


def src_abs(s):
    return os.path.normpath(str(resolve_src(s)))


for f in sorted(D.glob("*_values.tsv")):
    if "NOT_v221" in f.name:
        continue
    CUR = tsv(f)
    if not CUR:
        continue
    if "panel" not in CUR[0]:
        if f.name == "ed_fig11_values.tsv":
            ref_p = R / "research" / "big_proteins" / "results.tsv"
            if ref_p.exists() and tsv(ref_p) == CUR:
                ok += len(CUR)
            else:
                fails.append((f.name, "all", "ed_fig11", "differs from research/big_proteins/results.tsv"))
        continue
    for row in CUR:
        if row["panel"] in ("right",):         # Fig 6 counts: checked below
            continue
        try:
            err = check(row)
        except Exception as ex:          # noqa: BLE001
            err = "error %r" % ex
        if err:
            fails.append((f.name, row["panel"], row["series"], err))

# ---------------------------------------------------------------- cross-checks against primary files
x = []
ev = {n: json.load(open(R / "data/v221_bench/eval" / (n + ".json"))) for n in ("h2", "h1_domains", "h1_chains",
                                                                              "swissprot")}
glance = {(l.split("\t")[1], l.split("\t")[2]): float(l.split("\t")[3]) for l in open(R / "report/values/figs_v221_rerun.tsv")
          if l.startswith("glance\t")}
pairs = [("clean:h2:all queries", "ICARUS", 100 * ev["h2"]["readings"]["main"]["all queries"]["ICARUS"]["mean"]),
         ("clean:h2:all queries", "ICARUS --sensitive", 100 * ev["h2"]["readings"]["main"]["all queries"]["ICARUS (default)"]["mean"]),
         ("clean:h1_domains:all queries", "ICARUS", 100 * ev["h1_domains"]["readings"]["main"]["all queries"]["ICARUS"]["mean"]),
         ("clean:h1_domains:all queries", "LoL-align", 100 * ev["h1_domains"]["readings"]["main"]["all queries"]["LoL-align"]["mean"]),
         ("clean:h1_domains:all queries", "Foldseek", 100 * ev["h1_domains"]["readings"]["main"]["all queries"]["Foldseek"]["mean"]),
         ("clean:h1_chains:all queries", "LoL-align", 100 * ev["h1_chains"]["readings"]["main"]["all queries"]["LoL-align"]["mean"]),
         ("clean:h1_chains:all queries", "ICARUS --sensitive", 100 * ev["h1_chains"]["readings"]["main"]["all queries"]["ICARUS (default)"]["mean"]),
         ("clean:swissprot:other folds", "ICARUS", 100 * ev["swissprot"]["readings"]["other folds"]["ICARUS"]["mean"]),
         ("clean:swissprot:other folds", "ICARUS --sensitive", 100 * ev["swissprot"]["readings"]["other folds"]["ICARUS (default)"]["mean"]),
         ("clean:swissprot:other folds", "LoL-align", 100 * ev["swissprot"]["readings"]["other folds"]["LoL-align"]["mean"]),
         ("clean:swissprot:other folds", "Foldseek", 100 * ev["swissprot"]["readings"]["other folds"]["Foldseek"]["mean"])]
s = {(r["benchmark"], r["level"], r["program"]): float(r["first_fp_mean"]) for r in tsv(R / "report/values/search.tsv")}
for lev in ("superfamily", "fold", "metafold"):
    for prog in ("ICARUS", "LoL-align", "Foldseek"):
        pairs.append(("scope40:" + lev, prog, 100 * s[("scope40", lev, prog)]))
two = {(r["set"], r["program"]): float(r["mean_pct"]) for r in tsv(R / "data/v221_rerun/two_structures/values_v221.tsv")}
for st in ("BAliBASE 8", "Conformations", "HOMSTRAD-cp", "CP-seq"):
    pairs.append(("capability:" + st, "ICARUS", two[(st, "ICARUS")]))
for st in ("RIPC", "SISYPHUS", "MALIDUP", "MALIDUP-ns", "MALISAM", "MALISAM-ns", "MALIDUP hinge 25", "MALIDUP hinge 45"):
    pairs.append(("standard:" + st, "ICARUS", two[(st, "ICARUS")]))
for col, prog, val in pairs:
    tol = 0.006 if col.startswith("scope40") else 1e-6    # search.tsv is rounded to 4 decimals
    if not close(glance[(col, prog)], val, tol):
        x.append("Fig 6 cell %s / %s: glance %.4f, primary %.4f" % (col, prog, glance[(col, prog)], val))
# ED: as-drawn tables against the report's current values
ed = {(r["benchmark"], r["level"], r["program"]): r for r in tsv(D / "ed/ed6-9_search_values_as_drawn.tsv")}
for (b, l, p), r in ed.items():
    if b in ("scope40",) and (b, l, p) in s and p != "ICARUS + graph":
        if not close(r["first_fp_mean"], s[(b, l, p)], 1e-6):
            x.append("ED6 %s %s %s %s vs %s" % (b, l, p, r["first_fp_mean"], s[(b, l, p)]))
    if p == "ICARUS + tree" and b not in ("scope40", "scope40_weighted"):
        x.append("ED: 2.16.1 tree still drawn in %s" % b)
    if "graph" in p:
        x.append("ED: graph in %s" % b)
for b in ("scop40_sample", "partA", "partB"):
    old = json.load(open(R / ("report/values/search_%s.json" % b)))
    for (bb, l, p), r in ed.items():
        if bb == b and p in old and l in old[p] and p != "ICARUS + tree":
            if not close(r["first_fp_mean"], old[p][l]["mean"], 1e-3):
                x.append("ED %s %s %s %s vs report %s" % (b, l, p, r["first_fp_mean"], old[p][l]["mean"]))
c4 = tsv(D / "ed/ed4-5_values_as_drawn.tsv")
cref = {(r["set"], r["measure"], r["program"]): r for r in tsv(R / "report/figures/values_clean_v221.tsv")}
ds_map = {
    "PDB-test-5k (n=4,830)": "h2 all queries",
    "PDB-test-5k 300-query subset (n=273)": "h2 300 queries",
    "AF-dom-test-8k (n=6,972)": "h1_domains all queries",
    "AF-test-2k (n=1,694)": "h1_chains all queries",
    "Swiss-Prot 546,223 (n=99)": "swissprot",
}
prog_map = {
    "ICARUS2 (sensitive)": "ICARUS + tree",
    "ICARUS2 (default)": "ICARUS (default)",
    "ICARUS2 --fast": "ICARUS --fast",
    "ICARUS2 --exhaustive": "ICARUS",
    "ICARUS2 (E-value)": "ICARUS (E-value)",
}
for r in c4:
    dname = r.get("set") or r.get("dataset", "")
    mname = "mean sensitivity" if r["measure"].startswith("mean sensitivity") else r["measure"]
    pname = prog_map.get(r["program"], r["program"])
    k = (ds_map.get(dname, dname), mname, pname)
    if "tree" in pname and "swissprot" in k[0]:
        x.append("ED5: Swiss-Prot tree still present")
    lo_col = r.get("low") if "low" in r else r.get("ci_low")
    if k in cref and not (close(r["value"], cref[k]["value"], 1e-3) and close(lo_col or 0, cref[k]["low"] or 0, 1e-3)):
        x.append("ED4/5 %s differs from report: %s vs %s" % (k, r["value"], cref[k]["value"]))
print("values checked against their sources: %d ok, %d failed, %d carried over (not re-read: %s)" %
      (ok, len(fails), len(skipped), sorted({s_[2] for s_ in skipped})))
for f_ in fails:
    print("FAIL", *f_)
print("cross-checks: %d problems" % len(x))
for y in x:
    print("  ", y)
sys.exit(1 if fails or x else 0)
