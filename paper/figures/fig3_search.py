#!/usr/bin/env python3
"""Main Figure 3 (Option 1 Full Symmetry — Nature Biotechnology):
  a  Independent search benchmarks (strictly pairwise, uniform Analogs = FP)
  b  SCOPe40 remote homology benchmark (strictly pairwise, 3,566 queries, consensus metafold rule)
  c  Swiss-Prot 546k search sensitivity vs. CPU time Pareto frontier (strictly pairwise, 32 threads, LoL-align = 192.7 s)
  d  General UPGMA family-tree reranking across all five all-vs-all benchmarks (Pairwise -> + Own Tree, plus leave-out)

All values read directly from canonical v2.21.0 evaluation & symmetric tree summary JSON/TSV files.
Writes figures_v221/fig3.{pdf,png,_preview.png} and fig3_values.tsv.
"""
import csv
import json
import os

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import nmstyle as S
import v221common as C

R = S.ROOT
W, H = 180.0, 150.0
fig = S.figure(W, H)
ROWS = []

EVAL = os.path.join(R, "data", "v221_bench", "eval")
P_SEARCH = os.path.join(R, "report", "values", "search.tsv")
P_S40_JSON = os.path.join(R, "report", "values", "search_scope40.json")
P_CLEAN = os.path.join(R, "report", "figures", "values_clean_v221.tsv")
P_TIME = os.path.join(R, "data", "v221_timing", "TIMINGS_V221.md")
P_S40_DEF = os.path.join(R, "data", "v221_bench", "icarus", "scope40", "eval", "icarus_default.rocx")
P_TREE_STATS = os.path.join(R, "research", "tree_generality", "stats_final")

# Wong / Nature Biotechnology harmonized palette (colour on data glyphs only; neutral ink on all text)
IC_TREE = "#15437c"
IC_MAIN = S.ICARUS        # #2a78d6 vibrant cobalt: ICARUS2
RIVAL = S.RIVAL           # #eb6834 coral orange: LoL-align
TM_COL = "#cc79a7"        # Wong reddish-purple: TM-align
KPAX_COL = "#762a83"      # deep plum: KPAX
DALI_COL = "#c89614"      # amber gold: DALI
G_DARK = "#52514c"        # dark charcoal
G_MID1 = "#74726c"        # medium grey
G_MID2 = "#95938c"
G_LITE1 = "#b4b2ab"
G_LITE2 = "#cfcdc7"


def read_tsv(path):
    with open(path) as f:
        return list(csv.DictReader((l for l in f if not l.startswith("#")), delimiter="\t"))


search_rows = read_tsv(P_SEARCH)
s40_json = json.load(open(P_S40_JSON))
clean_rows = read_tsv(P_CLEAN)
_cache = {}


def js(name):
    if name not in _cache:
        with open(os.path.join(EVAL, name + ".json")) as f:
            _cache[name] = json.load(f)
    return _cache[name]


def jpath(name):
    return os.path.join(EVAL, name + ".json")


def smean(bench, level, prog):
    if bench == "scope40" and prog in s40_json and level in s40_json[prog]:
        v = s40_json[prog][level]
        return float(v["mean"]), float(v["low"]), float(v["high"])
    for r in search_rows:
        if r["benchmark"] == bench and r["level"] == level and r["program"] == prog:
            return float(r["first_fp_mean"]), float(r["low"]), float(r["high"])
    raise KeyError((bench, level, prog))


def clean_ci(setname, program):
    for r in clean_rows:
        if r["set"] == setname and r["measure"] == "mean sensitivity" and r["program"] == program:
            return float(r["value"]), float(r["low"]), float(r["high"])
    return None


def scope40_default_means():
    rows = read_tsv(P_S40_DEF)
    return {
        "family": float(np.mean([float(r["FAM"]) for r in rows])),
        "superfamily": float(np.mean([float(r["SFAM"]) for r in rows])),
        "fold": float(np.mean([float(r["FOLD"]) for r in rows])),
    }


S40_DEF = scope40_default_means()


def title(x, y, letter, text):
    S.letter(fig, x, y, letter, W, H)
    S.note(fig, x + 4.0, y + 0.25, text, W, H, fontsize=6.5, fontweight="bold")


# ================================================================== a: Independent search benchmarks (strictly pairwise)
title(1.0, 2.0, "a", "Independent search benchmarks (pairwise, analogs = FP)")

h2m = js("h2")["readings"]["main"]["all queries"]
h1dm = js("h1_domains")["readings"]["main"]["all queries"]
h1cm = js("h1_chains")["readings"]["main"]["all queries"]
sp_la = js("swissprot")["readings"]["look-alikes"]


def b_ci(ds_clean, sp_entry, key):
    if sp_entry is not None and "interval" in sp_entry:
        return sp_entry["interval"][0], sp_entry["interval"][1]
    if ds_clean is not None:
        ci = clean_ci(ds_clean, key)
        if ci:
            return ci[1], ci[2]
    return "", ""


datasets_a = [
    ("PDB-test-5k", "PDB-test-5k\n(n = 4,830)", "h2 all queries", None, {
        "ICARUS2": (h2m["ICARUS"]["mean"], "ICARUS", jpath("h2"), "readings/main/all queries/ICARUS/mean"),
        "ICARUS2 (default)": (h2m["ICARUS (default)"]["mean"], "ICARUS (default)", jpath("h2"), "readings/main/all queries/ICARUS (default)/mean"),
        "LoL-align": (h2m["LoL-align"]["mean"], "LoL-align", jpath("h2"), "readings/main/all queries/LoL-align/mean"),
        "Reseek": (h2m["Reseek"]["mean"], "Reseek", jpath("h2"), "readings/main/all queries/Reseek/mean"),
        "Foldseek": (h2m["Foldseek"]["mean"], "Foldseek", jpath("h2"), "readings/main/all queries/Foldseek/mean"),
    }),
    ("AF-dom-test-8k", "AF-dom-test-8k\n(n = 7,259)", "h1_domains", None, {
        "ICARUS2": (h1dm["ICARUS"]["mean"], "ICARUS", jpath("h1_domains"), "readings/main/all queries/ICARUS/mean"),
        "ICARUS2 (default)": (h1dm["ICARUS (default)"]["mean"], "ICARUS (default)", jpath("h1_domains"), "readings/main/all queries/ICARUS (default)/mean"),
        "LoL-align": (h1dm["LoL-align"]["mean"], "LoL-align", jpath("h1_domains"), "readings/main/all queries/LoL-align/mean"),
        "Reseek": (h1dm["Reseek"]["mean"], "Reseek", jpath("h1_domains"), "readings/main/all queries/Reseek/mean"),
        "Foldseek": (h1dm["Foldseek"]["mean"], "Foldseek", jpath("h1_domains"), "readings/main/all queries/Foldseek/mean"),
    }),
    ("AF-test-2k", "AF-test-2k\n(n = 1,733)", "h1_chains", None, {
        "ICARUS2": (h1cm["ICARUS"]["mean"], "ICARUS", jpath("h1_chains"), "readings/main/all queries/ICARUS/mean"),
        "ICARUS2 (default)": (h1cm["ICARUS (default)"]["mean"], "ICARUS (default)", jpath("h1_chains"), "readings/main/all queries/ICARUS (default)/mean"),
        "LoL-align": (h1cm["LoL-align"]["mean"], "LoL-align", jpath("h1_chains"), "readings/main/all queries/LoL-align/mean"),
        "Reseek": (h1cm["Reseek"]["mean"], "Reseek", jpath("h1_chains"), "readings/main/all queries/Reseek/mean"),
        "Foldseek": (h1cm["Foldseek"]["mean"], "Foldseek", jpath("h1_chains"), "readings/main/all queries/Foldseek/mean"),
    }),
    ("Swiss-Prot (546k, analogs = FP)", "Swiss-Prot 546k\n(n = 99)", None, sp_la, {
        "ICARUS2": (sp_la["ICARUS"]["mean"], "ICARUS", jpath("swissprot"), "readings/look-alikes/ICARUS/mean"),
        "ICARUS2 (default)": (sp_la["ICARUS (default)"]["mean"], "ICARUS (default)", jpath("swissprot"), "readings/look-alikes/ICARUS (default)/mean"),
        "LoL-align": (sp_la["LoL-align"]["mean"], "LoL-align", jpath("swissprot"), "readings/look-alikes/LoL-align/mean"),
        "Reseek": (sp_la["Reseek"]["mean"], "Reseek", jpath("swissprot"), "readings/look-alikes/Reseek/mean"),
        "Foldseek": (sp_la["Foldseek"]["mean"], "Foldseek", jpath("swissprot"), "readings/look-alikes/Foldseek/mean"),
    }),
]

axa = S.axes_mm(fig, 11.2, 16.5, 76.5, 41.0, W, H)

BARS_A = [
    ("ICARUS2", IC_MAIN),
    ("LoL-align", RIVAL),
    ("Reseek", G_MID1),
    ("Foldseek", G_LITE1),
]
bw = 0.178

for gi, (ds_key, ds_lbl, ds_clean, sp_dict, vals) in enumerate(datasets_a):
    if gi % 2 == 1:
        axa.axvspan(gi - 0.45, gi + 0.45, color="#f6f5f2", zorder=-1, lw=0)
    n_p = len(BARS_A)
    offs = (np.arange(n_p) - (n_p - 1) / 2.0) * (bw + 0.018)
    for (m, col), dx in zip(BARS_A, offs):
        v, raw_k, src, skey = vals[m]
        lo, hi = b_ci(ds_clean, sp_dict[raw_k] if sp_dict is not None else None, raw_k)
        bx = gi + dx
        is_ic = m.startswith("ICARUS2")
        axa.bar(bx, v, width=bw, color=col, edgecolor="white", linewidth=0.25, zorder=3)
        if lo != "" and hi != "":
            axa.plot([bx, bx], [lo, hi], color=S.INK if is_ic else S.INK2, lw=0.60, zorder=4, solid_capstyle="butt")
        top_y = hi if hi != "" else v
        if m == "ICARUS2" and "ICARUS2 (default)" in vals:
            dv, draw_k, dsrc, dskey = vals["ICARUS2 (default)"]
            dlo, dhi = b_ci(ds_clean, sp_dict[draw_k] if sp_dict is not None else None, draw_k)
            axa.plot([bx], [dv], marker="s", ms=3.0, mfc="white", mec=IC_TREE, mew=0.80, zorder=5, ls="none")
            ROWS.append(("a", "%s | ICARUS2 (default)" % ds_key, dv, dlo, dhi, dsrc, dskey + " (uniform analogs=FP rule)"))
            top_y = max(top_y, dv + 0.015)
        axa.text(bx, top_y + 0.020, "%.3f" % v, ha="center", va="bottom", rotation=90,
                 fontsize=5.0, fontweight="bold" if is_ic else "normal",
                 color=S.INK if is_ic else S.INK2, zorder=6)
        ROWS.append(("a", "%s | %s" % (ds_key, "ICARUS2 (all-pairs)" if m == "ICARUS2" else m),
                     v, lo, hi, src, skey + " (uniform analogs=FP rule)"))

axa.set_xlim(-0.52, len(datasets_a) - 0.48)
axa.set_ylim(0, 1.12)
axa.spines["left"].set_bounds(0.0, 1.0)
axa.set_xticks(range(len(datasets_a)))
axa.set_xticklabels([d[1] for d in datasets_a], fontsize=5.2, linespacing=1.08)
axa.tick_params(axis="x", length=0, pad=2.2)
axa.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
axa.set_yticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"])
axa.set_ylabel("Mean sensitivity up to first FP")
axa.set_xlabel("Dataset (FP in another superfamily; analogs = FP)", labelpad=2.2)

# Clean single-row + compact legend above Panel a
leg_a = [
    ("patch", IC_MAIN, "ICARUS2 (all-pairs)", True, 11.2, 8.2),
    ("sq", IC_TREE, "ICARUS2 (default)", True, 42.5, 8.2),
    ("patch", RIVAL, "LoL-align", False, 11.2, 12.0),
    ("patch", G_MID1, "Reseek", False, 42.5, 12.0),
    ("patch", G_LITE1, "Foldseek", False, 63.0, 12.0),
]
for kind, col, txt, bold, lx, ly in leg_a:
    if kind == "patch":
        fx, fy = S.f34_xy(lx, ly + 1.0, W, H)
        fig.add_artist(Rectangle((fx, fy), 2.7 / W, 1.9 / H, facecolor=col, edgecolor="none", transform=fig.transFigure))
    else:
        S.f34_glyph(fig, lx + 1.35, ly, W, H, marker="s", color=col, filled=False, ms=2.8, mew=0.75)
    S.note(fig, lx + 3.5, ly - 1.1, txt, W, H, fontsize=5.1,
           fontweight="bold" if bold else "normal", color=S.INK if bold else S.INK2)

S.note(fig, 11.2, 68.0, "All-pairs: --exhaustive (no prefilter).", W, H, fontsize=4.9, color=S.MUTED)


# ================================================================== b: SCOPe40 remote homology (strictly pairwise)
title(92.5, 2.0, "b", "SCOPe40 remote homology (pairwise, 3,566 queries)")

progs_b = [
    ("ICARUS", "ICARUS2 (all-pairs)", IC_MAIN, True),
    ("LoL-align", "LoL-align", RIVAL, False),
    ("TM-align", "TM-align", G_DARK, False),
    ("DALI", "DALI", G_MID1, False),
    ("KPAX", "KPAX", G_MID2, False),
    ("Reseek", "Reseek", G_LITE1, False),
    ("Foldseek", "Foldseek", G_LITE2, False),
]
levels_b = [("family", "Family"), ("superfamily", "Superfamily"), ("fold", "Fold")]

axb = S.axes_mm(fig, 102.5, 16.5, 75.5, 41.0, W, H)

bw_b = 0.112
n_pb = len(progs_b)
offs_b = (np.arange(n_pb) - (n_pb - 1) / 2.0) * (bw_b + 0.008)

for li, (lev_key, lev_lbl) in enumerate(levels_b):
    if li % 2 == 1:
        axb.axvspan(li - 0.46, li + 0.46, color="#f6f5f2", zorder=-1, lw=0)
    for (pkey, plbl, col, bold), dx in zip(progs_b, offs_b):
        m, lo, hi = smean("scope40", lev_key, pkey)
        bx = li + dx
        axb.bar(bx, m, width=bw_b, color=col, edgecolor="white", linewidth=0.25, zorder=3)
        axb.plot([bx, bx], [lo, hi], color=S.INK if bold else S.INK2, lw=0.55, zorder=4, solid_capstyle="butt")
        top_y = hi
        if pkey == "ICARUS":
            dm = S40_DEF[lev_key]
            axb.plot([bx], [dm], marker="s", ms=2.8, mfc="white", mec=IC_TREE, mew=0.75, zorder=5, ls="none")
            ROWS.append(("b", "SCOPe40 %s | ICARUS2 (default)" % lev_key, dm, "", "", P_S40_DEF, "mean %s" % lev_key))
            top_y = max(top_y, dm + 0.015)
        axb.text(bx, top_y + 0.018, "%.3f" % m, ha="center", va="bottom", rotation=90,
                 fontsize=5.0, fontweight="bold" if bold else "normal",
                 color=S.INK if bold else S.INK2, zorder=5)
        ROWS.append(("b", "SCOPe40 %s | %s" % (lev_key, plbl),
                     m, lo, hi, P_SEARCH, "benchmark=scope40 level=%s program=%s" % (lev_key, pkey)))

axb.set_xlim(-0.52, 2.52)
axb.set_ylim(0.0, 1.15)
axb.spines["left"].set_bounds(0.0, 1.0)
axb.set_xticks([0, 1, 2])
axb.set_xticklabels([l[1] for l in levels_b], fontsize=5.6, fontweight="bold")
axb.tick_params(axis="x", length=0, pad=2.5)
axb.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
axb.set_yticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"])
axb.set_ylabel("Mean sensitivity up to first FP")
axb.set_xlabel("SCOPe40 level (FP in another metafold)", labelpad=2.2)

# Clean 2-row legend above Panel b (7 pairwise bars + default square)
leg_b = [
    ("patch", IC_MAIN, "ICARUS2 (all-pairs)", True, 102.5, 8.2),
    ("sq", IC_TREE, "ICARUS2 (default)", True, 132.5, 8.2),
    ("patch", RIVAL, "LoL-align", False, 160.5, 8.2),
    ("patch", G_DARK, "TM-align", False, 102.5, 12.0),
    ("patch", G_MID1, "DALI", False, 121.0, 12.0),
    ("patch", G_MID2, "KPAX", False, 134.5, 12.0),
    ("patch", G_LITE1, "Reseek", False, 148.0, 12.0),
    ("patch", G_LITE2, "Foldseek", False, 163.5, 12.0),
]
for kind, col, txt, bold, lx, ly in leg_b:
    if kind == "patch":
        fx, fy = S.f34_xy(lx, ly + 1.0, W, H)
        fig.add_artist(Rectangle((fx, fy), 2.6 / W, 1.9 / H, facecolor=col, edgecolor="none", transform=fig.transFigure))
    else:
        S.f34_glyph(fig, lx + 1.3, ly, W, H, marker="s", color=col, filled=False, ms=2.7, mew=0.75)
    S.note(fig, lx + 3.3, ly - 1.1, txt, W, H, fontsize=5.0,
           fontweight="bold" if bold else "normal", color=S.INK if bold else S.INK2)


# ================================================================== c: Swiss-Prot sensitivity vs CPU cost (strictly pairwise)
Y_ROW2 = 75.5
title(1.0, Y_ROW2, "c", "Swiss-Prot sensitivity vs. CPU time (546k models)")

CPU = {
    "Foldseek": (3.07, "Foldseek -e 10 (search + convertalis)"),
    "ICARUS --fast": (30.74, "ICARUS --fast (99)"),
    "ICARUS (default)": (186.88, "ICARUS (default) (99)"),
    "LoL-align": (192.67, "LoL-align -e inf (0.637; search + convertalis)"),
    "ICARUS": (5456.48, "ICARUS --exhaustive (10)"),
}
DEF10 = (193.43, "ICARUS (default) (10)")

axc = S.axes_mm(fig, 11.2, Y_ROW2 + 13.0, 62.0, 48.0, W, H)
axc.set_xscale("log")

sp = js("swissprot")["readings"]["other folds"]

# Subtle pairwise Pareto frontier
pareto_pw = ["Foldseek", "ICARUS --fast", "ICARUS (default)", "ICARUS"]
axc.plot([CPU[k][0] for k in pareto_pw], [sp[k]["mean"] for k in pareto_pw],
         color="#9ec5f4", lw=1.15, ls="-", zorder=2)

# Subtle Reseek sensitivity reference line (not timed in 32-thread Set C campaign)
res_m = sp["Reseek"]["mean"]
axc.axhline(res_m, color=G_LITE1, lw=0.75, ls=":", zorder=1)
axc.text(28000, res_m - 0.008, "Reseek (%.3f)" % res_m, fontsize=4.9, ha="right", va="top", color=S.MUTED)
ROWS.append(("c", "Swiss-Prot other folds | Reseek (mean sensitivity)", res_m,
             sp["Reseek"]["interval"][0], sp["Reseek"]["interval"][1],
             jpath("swissprot"), "readings/other folds/Reseek/mean, interval"))

# Carefully spaced labels (ZERO overlap between ICARUS2 default at 186.9 s and LoL-align at 192.7 s!)
# (json_key, label, color, marker, text_xy, ha, va, time_fmt, lmode)
pts_c = [
    ("Foldseek", "Foldseek", G_DARK, "o", (4.0, 0.722), "center", "bottom", "%.1f s", "top"),
    ("ICARUS --fast", "ICARUS2 --fast", IC_MAIN, "D", (24.0, 0.785), "center", "bottom", "%.1f s", "top"),
    ("ICARUS (default)", "ICARUS2 (default)", IC_MAIN, "s", (260.0, 0.855), "center", "bottom", "%.1f s", "top"),
    ("LoL-align", "LoL-align", RIVAL, "o", (680.0, 0.598), "center", "top", "%.1f s", "lol"),
    ("ICARUS", "ICARUS2\n(all-pairs)*", IC_MAIN, "o", (6800.0, 0.628), "center", "top", "%s s", "bot"),
]

for key, label, col, mk, (tx, ty), ha, va, tfmt, lmode in pts_c:
    v = sp[key]
    m, (lo, hi) = v["mean"], v["interval"]
    t, tkey = CPU[key]
    isic = key.startswith("ICARUS")
    # Small visual x-nudge (2% on log scale, invisible visually) keeps default (186.9) and LoL-align (192.7) CI whiskers cleanly separated
    t_draw = t * 0.94 if key == "ICARUS (default)" else (t * 1.06 if key == "LoL-align" else t)
    axc.plot([t_draw, t_draw], [lo, hi], color=col, lw=0.90, zorder=3, solid_capstyle="butt")
    axc.plot([t_draw], [m], marker=mk, ms=4.2 if mk != "D" else 3.8, color=col,
             mfc=col, mec="white", mew=0.45, zorder=5, ls="none")
    t_str = (tfmt % format(round(t), ",")) if "%s" in tfmt else (tfmt % t)
    full_txt = "%s\n%.3f · %s" % (label, m, t_str)
    axc.text(tx, ty, full_txt, fontsize=5.0, ha=ha, va=va,
             fontweight="bold" if isic else "normal",
             color=S.INK if isic else S.INK2, linespacing=1.10, zorder=6)
    if lmode == "top":
        axc.plot([t_draw, tx], [hi + 0.008, ty - 0.006], color=S.MUTED, lw=0.40, zorder=1)
    elif lmode == "lol":
        axc.plot([t_draw * 1.08, tx * 0.80], [m - 0.015, ty + 0.006], color=S.MUTED, lw=0.40, zorder=1)
    else:
        axc.plot([t_draw, tx], [lo - 0.008, ty + 0.006], color=S.MUTED, lw=0.40, zorder=1)

    row_lbl = label.replace("\n", " ").rstrip("*")
    ROWS.append(("c", "Swiss-Prot other folds | %s (mean sensitivity)" % row_lbl, m, lo, hi,
                 jpath("swissprot"), "readings/other folds/%s/mean, interval" % key))
    ROWS.append(("c", "Swiss-Prot | %s (CPU s per query)" % row_lbl, t, "", "", P_TIME,
                 "set C table: %s" % tkey))

ROWS.append(("c", "Swiss-Prot | ICARUS2 (default), 10 timing queries (CPU s per query)", DEF10[0], "", "",
             P_TIME, "set C table: %s" % DEF10[1]))

axc.set_xlim(1.3, 35000)
axc.set_xticks([10, 100, 1000, 10000])
axc.set_xticklabels(["10", "100", "1,000", "10,000"])
axc.minorticks_off()
axc.set_ylim(0.45, 0.96)
axc.spines["left"].set_bounds(0.50, 0.90)
axc.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
axc.set_xlabel("CPU time per query (s, log scale; 32 threads)", labelpad=2.2)
axc.set_ylabel("Mean sensitivity up to first FP (other fold)")
S.note(fig, 11.2, Y_ROW2 + 6.4,
       "* all-pairs (--exhaustive, no prefilter); CPU from 10 of 99 queries (default: %d s); error bars: 95%% CI." % round(DEF10[0]),
       W, H, fontsize=4.9, color=S.MUTED)


# ================================================================== d: General UPGMA tree reranking across 5 benchmarks
title(84.5, Y_ROW2, "d", "General UPGMA tree reranking across aligners")

def load_sum(fn):
    return {r["arm"]: r for r in json.load(open(os.path.join(P_TREE_STATS, fn)))}


def load_s40_sum():
    out = {}
    for sl in ("icarus", "tmalign", "lolalign", "dali_reseek", "foldseek"):
        for r in json.load(open(os.path.join(P_TREE_STATS, f"pq_scope40_{sl}_summary.json"))):
            out[(r["arm"], r["regime"], r["rule"])] = r
    return out


s_h2 = load_sum("perquery_h2_summary.json")
s_h1d = load_sum("perquery_h1_domains_summary.json")
s_h1c = load_sum("perquery_h1_chains_summary.json")
s_pA = load_sum("perquery_partA_summary.json")
s_s40 = load_s40_sum()

# 5 benchmark blocks: (bench_label, [(method_short, color, bold, base, tree, lo_tree, src_note)])
TREE_BLOCKS = [
    ("PDB-test-5k", [
        ("ICARUS2", IC_MAIN, True, s_h2["ICARUS2 (exhaustive) [official .ict]"]["base_main"],
         s_h2["ICARUS2 (exhaustive) [official .ict]"]["tree_main"],
         s_h2["ICARUS2 (exhaustive) [official .ict]"]["tree_lo"], "perquery_h2_summary.json"),
        ("LoL-align", RIVAL, False, s_h2["LoL-align (lolscore) [2-stage fam=0.65]"]["base_main"],
         s_h2["LoL-align (lolscore) [2-stage fam=0.65]"]["tree_main"],
         s_h2["LoL-align (lolscore) [2-stage fam=0.55]"]["tree_lo"], "perquery_h2_summary.json"),
        ("Foldseek (bits)", G_DARK, False, s_h2["Foldseek exh (bits) [2-stage fam=250]"]["base_main"],
         s_h2["Foldseek exh (bits) [2-stage fam=250]"]["tree_main"],
         s_h2["Foldseek exh (bits) [2-stage fam=250]"]["tree_lo"], "perquery_h2_summary.json"),
        ("Reseek", G_MID2, False, s_h2["Reseek (-log10 P) [1-stage miss=0.0]"]["base_main"],
         s_h2["Reseek (-log10 P) [1-stage miss=0.0]"]["tree_main"],
         s_h2["Reseek (-log10 P) [1-stage miss=0.0]"]["tree_lo"], "perquery_h2_summary.json"),
    ]),
    ("AF-dom-test-8k", [
        ("ICARUS2", IC_MAIN, True, s_h1d["ICARUS2 (exhaustive) [official .ict]"]["base_main"],
         s_h1d["ICARUS2 (exhaustive) [official .ict]"]["tree_main"],
         s_h1d["ICARUS2 (exhaustive) [official .ict]"]["tree_lo"], "perquery_h1_domains_summary.json"),
        ("Foldseek (bits)", G_DARK, False, s_h1d["Foldseek exh (bits) [1-stage]"]["base_main"],
         s_h1d["Foldseek exh (bits) [1-stage]"]["tree_main"],
         s_h1d["Foldseek exh (bits) [1-stage]"]["tree_lo"], "perquery_h1_domains_summary.json"),
        ("LoL-align", RIVAL, False, s_h1d["LoL-align (lolscore) [1-stage]"]["base_main"],
         s_h1d["LoL-align (lolscore) [1-stage]"]["tree_main"],
         s_h1d["LoL-align (lolscore) [1-stage]"]["tree_lo"], "perquery_h1_domains_summary.json"),
        ("Reseek", G_MID2, False, s_h1d["Reseek (-log10 P) [1-stage miss=0.0]"]["base_main"],
         s_h1d["Reseek (-log10 P) [1-stage miss=0.0]"]["tree_main"],
         s_h1d["Reseek (-log10 P) [1-stage miss=0.0]"]["tree_lo"], "perquery_h1_domains_summary.json"),
    ]),
    ("AF-test-2k", [
        ("LoL-align (prob)", RIVAL, False, s_h1c["LoL-align (logit prob) [1-stage]"]["base_main"],
         s_h1c["LoL-align (logit prob) [1-stage]"]["tree_main"],
         s_h1c["LoL-align (logit prob) [1-stage]"]["tree_lo"], "perquery_h1_chains_summary.json"),
        ("Foldseek (bits)", G_DARK, False, s_h1c["Foldseek exh (bits) [1-stage]"]["base_main"],
         s_h1c["Foldseek exh (bits) [1-stage]"]["tree_main"],
         s_h1c["Foldseek exh (bits) [1-stage]"]["tree_lo"], "perquery_h1_chains_summary.json"),
        ("ICARUS2", IC_MAIN, True, s_h1c["ICARUS2 (exhaustive) [official .ict]"]["base_main"],
         s_h1c["ICARUS2 (exhaustive) [official .ict]"]["tree_main"],
         s_h1c["ICARUS2 (exhaustive) [official .ict]"]["tree_lo"], "perquery_h1_chains_summary.json"),
        ("Reseek", G_MID2, False, s_h1c["Reseek (-log10 P) [1-stage miss=0.0]"]["base_main"],
         s_h1c["Reseek (-log10 P) [1-stage miss=0.0]"]["tree_main"],
         s_h1c["Reseek (-log10 P) [1-stage miss=0.0]"]["tree_lo"], "perquery_h1_chains_summary.json"),
    ]),
    ("PDB-2025\n(ECOD X)", [
        ("ICARUS2", IC_MAIN, True, s_pA["ICARUS2 [official db.ict]"]["base_head"],
         s_pA["ICARUS2 [official db.ict]"]["tree_head"],
         s_pA["ICARUS2 [official db.ict]"]["tree_lo_head"], "perquery_partA_summary.json"),
        ("KPAX", KPAX_COL, False, s_pA["KPAX (G-score) [1-stage miss=0.0]"]["base_head"],
         s_pA["KPAX (G-score) [1-stage miss=0.0]"]["tree_head"],
         s_pA["KPAX (G-score) [1-stage miss=0.0]"]["tree_lo_head"], "perquery_partA_summary.json"),
        ("LoL-align", RIVAL, False, s_pA["LoL-align (lolscore) [1-stage]"]["base_head"],
         s_pA["LoL-align (lolscore) [1-stage]"]["tree_head"],
         s_pA["LoL-align (lolscore) [1-stage]"]["tree_lo_head"], "perquery_partA_summary.json"),
        ("DALI", DALI_COL, False, s_pA["DALI (Z-score) [1-stage miss=0.0]"]["base_head"],
         s_pA["DALI (Z-score) [1-stage miss=0.0]"]["tree_head"],
         s_pA["DALI (Z-score) [1-stage miss=0.0]"]["tree_lo_head"], "perquery_partA_summary.json"),
        ("Foldseek (bits)", G_DARK, False, s_pA["Foldseek exh (bits) [1-stage]"]["base_head"],
         s_pA["Foldseek exh (bits) [1-stage]"]["tree_head"],
         s_pA["Foldseek exh (bits) [1-stage]"]["tree_lo_head"], "perquery_partA_summary.json"),
    ]),
    ("SCOPe40\n(fold)", [
        ("ICARUS2", IC_MAIN, True, s_s40[("ICARUS2 exh [pairwise]", "full_3566", "meta")]["fold"],
         s_s40[("ICARUS2 exh [official tree]", "full_placed", "meta")]["fold"],
         s_s40[("ICARUS2 exh [official tree]", "leaveout_689", "meta")]["fold"], "pq_scope40_icarus_summary.json"),
        ("TM-align", TM_COL, False, s_s40[("TM-align (TM-score) [pairwise]", "full_3566", "meta")]["fold"],
         s_s40[("TM-align (TM-score) [1-stage]", "full_placed", "meta")]["fold"],
         s_s40[("TM-align (TM-score) [1-stage]", "leaveout_689", "meta")]["fold"], "pq_scope40_tmalign_summary.json"),
        ("LoL-align", RIVAL, False, s_s40[("LoL-align (lolscore) [pairwise]", "full_3566", "meta")]["fold"],
         s_s40[("LoL-align (lolscore) [2-stage fam=0.55]", "full_placed", "meta")]["fold"],
         s_s40[("LoL-align (lolscore) [2-stage fam=0.55]", "leaveout_689", "meta")]["fold"], "pq_scope40_lolalign_summary.json"),
        ("DALI", DALI_COL, False, s_s40[("DALI (Z-score) [pairwise]", "full_3566", "meta")]["fold"],
         s_s40[("DALI (Z-score) [1-stage miss=0.0]", "full_placed", "meta")]["fold"],
         s_s40[("DALI (Z-score) [1-stage miss=0.0]", "leaveout_689", "meta")]["fold"], "pq_scope40_dali_reseek_summary.json"),
        ("Foldseek (bits)", G_DARK, False, s_s40[("Foldseek exh (bits) [pairwise]", "full_3566", "meta")]["fold"],
         s_s40[("Foldseek exh (bits) [1-stage miss=0.0]", "full_placed", "meta")]["fold"],
         s_s40[("Foldseek exh (bits) [1-stage miss=0.0]", "leaveout_689", "meta")]["fold"], "pq_scope40_foldseek_summary.json"),
    ]),
]

axd = S.axes_mm(fig, 122.0, Y_ROW2 + 13.0, 55.5, 48.0, W, H)

# Lay out y coordinates cleanly with subtle group gaps & alternating bands
y_cur = 0.0
group_centers = []
row_items = []
for bi, (blbl, entries) in enumerate(TREE_BLOCKS):
    y_start = y_cur
    for ent in entries:
        row_items.append((y_cur, bi, blbl, ent))
        y_cur += 1.0
    y_end = y_cur - 1.0
    group_centers.append((blbl, 0.5 * (y_start + y_end), y_start - 0.45, y_end + 0.45))
    y_cur += 0.72

y_max = y_cur - 0.72 + 0.45

for bi, (blbl, yc, ys0, ys1) in enumerate(group_centers):
    if bi % 2 == 1:
        axd.axhspan(ys0, ys1, color="#f6f5f2", zorder=-1, lw=0)
    if bi > 0:
        axd.axhline(ys0 - 0.14, color=S.HAIR, lw=0.45, zorder=0)
    # Clean benchmark label in left margin (right-aligned at ~101 mm, leaving ~14 mm white gutter from axc)
    axd.text(-0.375, yc, blbl, transform=axd.get_yaxis_transform(), ha="right", va="center",
             fontsize=4.9, fontweight="bold", color=S.INK, linespacing=1.02, clip_on=False)

for y, bi, blbl, (mlbl, col, bold, bval, tval, loval, src_fn) in row_items:
    # Connecting segment + crisp arrowhead from pairwise -> + own tree
    axd.annotate(
        "", xy=(tval, y), xytext=(bval, y),
        arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22", color=col,
                        lw=1.05 if bold else 0.85, shrinkA=1.8, shrinkB=1.4),
        zorder=3,
    )
    axd.plot([bval], [y], marker="o", ms=2.6, mfc="white", mec=col, mew=0.75, ls="none", zorder=4)
    axd.plot([tval], [y], marker="o", ms=2.9 if bold else 2.6, mfc=col, mec="white", mew=0.30, ls="none", zorder=5)
    # Show tree-reranked value crisply on right of arrow
    axd.text(tval + 0.016, y, "%.3f" % tval, ha="left", va="center", fontsize=4.65,
             fontweight="bold" if bold else "normal", color=S.INK if bold else S.INK2, zorder=6)
    # Put method label cleanly in left axis tick column
    axd.text(-0.020, y, mlbl, transform=axd.get_yaxis_transform(), ha="right", va="center",
             fontsize=4.65, fontweight="bold" if bold else "normal",
             color=S.INK if bold else S.INK2, clip_on=False)

    bclean = blbl.replace("\n", " ")
    src_p = os.path.join("research", "tree_generality", "stats_final", src_fn)
    ROWS.append(("d", "%s | %s (pairwise)" % (bclean, mlbl), round(bval, 6), "", "", src_p, "pairwise baseline"))
    ROWS.append(("d", "%s | %s (+ own tree, in-tree)" % (bclean, mlbl), round(tval, 6), "", "", src_p, "own UPGMA tree in-tree"))
    ROWS.append(("d", "%s | %s (+ own tree, leave-out)" % (bclean, mlbl), round(loval, 6), "", "", src_p, "own UPGMA tree canonical leave-out"))

axd.set_ylim(y_max, -0.55)
axd.set_xlim(0.10, 1.07)
axd.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
axd.set_xticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"])
axd.set_yticks([])
axd.spines["left"].set_visible(False)
axd.set_xlabel("Mean sensitivity up to first FP (pairwise → + own tree)", labelpad=2.2)

# Clean inline glyph key above Panel d (zero clipping on 180 mm canvas)
ky_d = Y_ROW2 + 7.2
S.f34_glyph(fig, 89.5, ky_d, W, H, marker="o", color=IC_MAIN, filled=False, ms=2.8, mew=0.8)
S.note(fig, 91.8, ky_d - 1.15, "Pairwise", W, H, fontsize=5.0, color=S.INK2)
S.f34_line(fig, 106.5, 112.0, ky_d, W, H, color=IC_MAIN, lw=1.0)
S.f34_glyph(fig, 112.5, ky_d, W, H, marker="o", color=IC_MAIN, filled=True, ms=2.9, mew=0.3)
S.note(fig, 115.0, ky_d - 1.15, "+ Own UPGMA tree (leave-out in Supp. Fig. 8)", W, H, fontsize=4.9, fontweight="bold", color=S.INK)

S.save(fig, "fig3")
C.write_values("fig3", ROWS)
print("Saved Option 1 fig3.{pdf,png,_preview.png} and fig3_values.tsv (%d rows)." % len(ROWS))
