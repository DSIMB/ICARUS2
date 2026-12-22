#!/usr/bin/env python3
"""Main Figure 5 (Wave 3 Nature Biotechnology redesign): Multiple structural alignment (icarus msa).

All values read directly from v2.21.0 primary files:
  a, b  report/values/msa.tsv (HOMSTRAD 576, MALIDUP 114, MALISAM 63, SISYPHUS 106 test halves)
  c     data/lolalign/pairwise/msa_capability.tsv (HOMSTRAD-cp 135, BAliBASE 8 5, Conformations 22)
  d, e  data/v221_timing/K/times.tsv (v2.21.0 on 16-core Intel Xeon w5-3435X, 1-32 threads, up to 100k)
  f, g  two examples drawn by fig5_examples.py from fig5_build/ (fig5_examples_data.py reads the alignments of
        the runs behind a and c; fig5_render_examples.py renders the structures)
"""
import collections
import csv
import os

import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import FixedLocator, NullLocator

import nmstyle as S
import v221common as C

R = S.ROOT
P_MSA = os.path.join(R, "report", "values", "msa.tsv")
P_CAP = os.path.join(R, "data", "lolalign", "pairwise", "msa_capability.tsv")
P_K = os.path.join(R, "data", "v221_timing", "K", "times.tsv")

msa_rows = list(csv.DictReader(open(P_MSA), delimiter="\t"))
cap_rows = list(csv.DictReader(open(P_CAP), delimiter="\t"))
ROWS = []

# Harmonized Nature Biotechnology palette (fills/strokes only; neutral dark ink on all text)
IC_MAIN = S.ICARUS         # #2a78d6 bold cobalt: ICARUS2
IC_STAR = "#1d93a8"        # crisp blue-teal: ICARUS2 --method star
IC_DARK = "#15437c"
FM_REF = S.RIVAL           # #eb6834 coral orange: FoldMason refined
FM_STD = "#f3a581"         # soft coral: FoldMason
US_COL = "#6c6a64"         # dark slate grey: US-align -mm 4
MTM_COL = "#b6b4ad"        # light warm grey: mTM-align

PROGRAMS = ["ICARUS", "ICARUS (star)", "FoldMason refined", "FoldMason", "US-align -mm 4", "mTM-align"]
PROG_STYLE = {
    "ICARUS":            (IC_MAIN, "ICARUS2", True),
    "ICARUS (star)":     (IC_STAR, "ICARUS2 --method star", True),
    "FoldMason refined": (FM_REF,  "FoldMason refined", False),
    "FoldMason":         (FM_STD,  "FoldMason", False),
    "US-align -mm 4":    (US_COL,  "US-align -mm 4", False),
    "mTM-align":         (MTM_COL, "mTM-align", False),
}

SETS_AB = [
    ("HOMSTRAD, test half (576 families)", "HOMSTRAD\n(576)"),
    ("MALIDUP, test half (114 families)",  "MALIDUP\n(114)"),
    ("MALISAM, test half (63 families)",   "MALISAM\n(63)"),
    ("SISYPHUS, test half (106 families)", "SISYPHUS\n(106)"),
]


def collect_ab(measure):
    out = collections.OrderedDict()
    for key, lab in SETS_AB:
        out[lab] = {}
        for r in msa_rows:
            if r["set"] == key and r["program"] in PROGRAMS:
                if measure == "sp":
                    t = (float(r["sp"]), float(r["sp_low"]), float(r["sp_high"]))
                else:
                    t = (float(r["msa_lddt_x100"]), float(r["lddt_low"]), float(r["lddt_high"]))
                out[lab][r["program"]] = t
                plab = PROG_STYLE[r["program"]][1]
                ROWS.append(("a" if measure == "sp" else "b",
                             "%s | %s | %s" % (lab.replace("\n", " "), plab,
                                               "SP (%)" if measure == "sp" else "MSA-LDDT x100"),
                             *t, P_MSA,
                             "set=%s program=%s columns %s" % (
                                 key, r["program"],
                                 "sp,sp_low,sp_high" if measure == "sp" else "msa_lddt_x100,lddt_low,lddt_high")))
    return out


SP = collect_ab("sp")
LDDT = collect_ab("lddt")

CAPN = {"ICARUS msa, star": "ICARUS (star)", "ICARUS msa": "ICARUS"}
SETS_C = [
    ("HOMSTRAD-cp", "HOMSTRAD-cp\n(135)"),
    ("BAliBASE 8", "BAliBASE 8\n(5)"),
    ("Conformations", "Two conformations\n(22 proteins)"),
]
CAPS = collections.OrderedDict()
for key, lab in SETS_C:
    CAPS[lab] = {}
    for r in cap_rows:
        if r["set"] == key:
            p = CAPN.get(r["program"], r["program"])
            if p in PROGRAMS:
                t = (float(r["mean_pct"]), float(r["low"]), float(r["high"]))
                CAPS[lab][p] = t
                ROWS.append(("c", "%s | %s | reference pairs (%%)" % (key, PROG_STYLE[p][1]),
                             *t, P_CAP, "set=%s program=%s" % (key, r["program"])))

# Scaling data (set K, v2.21.0)
NSTRUCT = {
    "glob6": 6, "glob41": 41, "adk109": 109, "adk209": 209, "adk309": 309, "adk1009": 1009,
    "sdr100": 100, "sdr300": 300, "sdr1000": 1000, "lysr100": 100, "lysr300": 300, "lysr1000": 1000,
    "kas3000": 3000, "kas10000": 10006, "sdr100k": 100000, "lysr100k": 100000,
}
runs = collections.defaultdict(list)
for r in csv.DictReader(open(P_K), delimiter="\t"):
    parts = r["step"].split(".")
    if len(parts) != 4 or r["exit"] != "0":
        continue
    st, tool, th, _ = parts
    runs[(st, tool, int(th[1:]))].append((float(r["wall_s"]), float(r["maxrss_kB"]) * 1024 / 1e9))

best = collections.defaultdict(dict)
TOOLN = {"icarus": "ICARUS2", "foldmason": "FoldMason", "foldmason_precluster": "FoldMason --precluster"}
for (st, tool, th), v in runs.items():
    w = float(np.median([a for a, _ in v]))
    pk = float(np.median([b for _, b in v]))
    t = "ICARUS" if tool == "icarus" else "FoldMason"
    k = (NSTRUCT[st], st)
    if t not in best[k] or w < best[k][t][0]:
        best[k][t] = (w, pk, TOOLN[tool], th, len(v))

SPEED = {}
for t in ("ICARUS", "FoldMason"):
    ks = sorted(k for k in best if t in best[k])
    SPEED[t] = ks
    for k in ks:
        w, pk, tool, th, nr = best[k][t]
        raw_tool = {v: kk for kk, v in TOOLN.items()}[tool]
        ROWS.append(("d", "%s (%d structures) | %s | wall s (fastest thread count: %d)" % (k[1], k[0], tool, th),
                     w, "", "", P_K, "steps %s.%s.t%d.r* (median of %d runs)" % (k[1], raw_tool, th, nr)))
        ROWS.append(("e", "%s (%d structures) | %s | peak GB at that thread count" % (k[1], k[0], tool),
                     pk, "", "", P_K, "steps %s.%s.t%d.r* maxrss_kB x 1024 / 1e9 (median of %d runs)" %
                     (k[1], raw_tool, th, nr)))

# ------------------------------------------------------------------ Layout (180.0 x 184.5 mm <= 185.0 mm)
W, H = 180.0, 184.5
fig = S.figure(W, H)


def title(x, y, letter, text):
    S.letter(fig, x, y, letter, W, H)
    S.note(fig, x + 4.0, y + 0.25, text, W, H, fontsize=6.5, fontweight="bold")


# Shared single-row legend across top of a & b (y = 7.5 mm)
LEG_X = [11.5, 31.0, 63.5, 93.0, 114.5, 142.5]
for p, lx in zip(PROGRAMS, LEG_X):
    col, plab, bold = PROG_STYLE[p]
    ly = 7.5
    fx, fy = S.f34_xy(lx, ly + 1.0, W, H)
    fig.add_artist(Rectangle((fx, fy), 2.8 / W, 2.0 / H, facecolor=col, edgecolor="none", transform=fig.transFigure))
    S.note(fig, lx + 3.5, ly - 1.1, plab, W, H, fontsize=5.15,
           fontweight="bold" if bold else "normal", color=S.INK if bold else S.INK2)


def draw_vbars(ax, data_dict, ylim, y_bound, yticks, ylabel, highlight_star=False):
    n_g = len(data_dict)
    n_p = len(PROGRAMS)
    bw = 0.125
    offs = (np.arange(n_p) - (n_p - 1) / 2.0) * (bw + 0.010)
    for gi, (glab, d) in enumerate(data_dict.items()):
        if gi % 2 == 1:
            ax.axvspan(gi - 0.45, gi + 0.45, color="#f6f5f2", zorder=-1, lw=0)
        for p, dx in zip(PROGRAMS, offs):
            if p not in d:
                continue
            m, lo, hi = d[p]
            col, _, is_ic = PROG_STYLE[p]
            bx = gi + dx
            ax.bar(bx, m, width=bw, color=col, edgecolor="white", linewidth=0.25, zorder=3)
            ax.plot([bx, bx], [lo, hi], color=S.INK if is_ic else S.INK2, lw=0.55, zorder=4, solid_capstyle="butt")
            bold_lbl = (p == "ICARUS (star)") if (highlight_star and "conformations" not in glab.lower()) else (p == "ICARUS")
            ax.text(bx, hi + ylim[1] * 0.016, "%.1f" % m, ha="center", va="bottom", rotation=90,
                    fontsize=5.0, fontweight="bold" if bold_lbl else "normal",
                    color=S.INK if bold_lbl else S.INK2, zorder=5)
    ax.set_xlim(-0.52, n_g - 0.48)
    ax.set_ylim(*ylim)
    ax.spines["left"].set_bounds(0, y_bound)
    ax.set_xticks(range(n_g))
    ax.set_xticklabels(list(data_dict.keys()), fontsize=5.2, linespacing=0.98)
    ax.tick_params(axis="x", length=0, pad=2.2)
    ax.set_yticks(yticks)
    ax.set_ylabel(ylabel)


# ================================================================== a & b: Vertical grouped bar charts
title(1.0, 1.4, "a", "Reference recovery on held-out test sets")
axa = S.axes_mm(fig, 11.5, 12.2, 75.5, 32.5, W, H)
draw_vbars(axa, SP, ylim=(0, 117), y_bound=100, yticks=[0, 20, 40, 60, 80, 100], ylabel="Sum-of-pairs score (%)")

title(92.0, 1.4, "b", "Local geometry (superposition-free)")
axb = S.axes_mm(fig, 102.5, 12.2, 75.5, 32.5, W, H)
draw_vbars(axb, LDDT, ylim=(0, 95), y_bound=80, yticks=[0, 20, 40, 60, 80], ylabel="MSA-LDDT (×100)")


# ================================================================== c: Rearrangements schematic + vertical grouped bars
YC = 53.2
title(1.0, YC, "c", "Rearrangements & alternative conformations")

sch = S.axes_mm(fig, 12.0, YC + 4.8, 72.5, 10.6, W, H)
sch.set_xlim(0, 72.5)
sch.set_ylim(10.6, 0)
sch.axis("off")
SEG = {"1": "#d9d7d1", "2": "#b3b0a9", "3": "#73706a"}
ref_b = [("1", 12.2), ("2", 23.8), ("3", 35.4)]
mem_b = [("3", 12.2), ("1", 23.8), ("2", 35.4)]
for row, yb in ((ref_b, 0.9), (mem_b, 6.9)):
    sch.plot([11.2, 46.2], [yb + 1.25] * 2, color=S.MUTED, lw=0.5, zorder=1)
    for s, x0 in row:
        sch.add_patch(FancyBboxPatch((x0, yb), 10.2, 2.5, boxstyle="round,pad=0,rounding_size=0.6",
                                     fc=SEG[s], ec="white", lw=0.4, zorder=2))
        sch.text(x0 + 5.1, yb + 1.3, s, ha="center", va="center", fontsize=5.1,
                 color="white" if s == "3" else S.INK, fontweight="bold", zorder=3)
xr = {s: x for s, x in ref_b}
xm = {s: x for s, x in mem_b}
for s in "123":
    dashed = (s == "3")
    sch.plot([xr[s] + 5.1, xm[s] + 5.1], [3.5, 6.8],
             color=IC_STAR if dashed else S.INK2, lw=0.85 if dashed else 0.65,
             ls=(0, (1.8, 1.1)) if dashed else "-", zorder=1)
sch.text(10.4, 2.2, "reference", ha="right", va="center", fontsize=5.0, color=S.INK2)
sch.text(10.4, 8.2, "permuted\nmember", ha="right", va="center", fontsize=5.0, color=S.INK2, linespacing=0.95)
# Explicit line keys instead of coloured text
sch.plot([47.6, 51.0], [2.4, 2.4], color=S.INK2, lw=0.75, zorder=2)
sch.text(51.8, 2.4, "sequential order", ha="left", va="center", fontsize=5.0, color=S.INK2)
sch.plot([47.6, 51.0], [7.6, 7.6], color=IC_STAR, lw=1.0, ls=(0, (1.8, 1.1)), zorder=2)
sch.text(51.8, 7.6, "kept by\nICARUS2 --method star", ha="left", va="center", fontsize=5.0,
         color=S.INK, fontweight="bold", linespacing=1.02)

axc = S.axes_mm(fig, 11.5, YC + 17.2, 71.5, 34.0, W, H)
draw_vbars(axc, CAPS, ylim=(0, 120), y_bound=100, yticks=[0, 20, 40, 60, 80, 100],
           ylabel="Reference pairs recovered (%)", highlight_star=True)


# ================================================================== d & e: Scaling up to 100,000 structures
title(88.5, YC, "d", "Wall-clock time across family sizes")
title(135.5, YC, "e", "Peak memory across family sizes")
S.note(fig, 89.0, YC + 5.0,
       "Globins, ADK, LysR, SDR & KAS (16-core Xeon w5-3435X; fastest of 1–32 threads; line = median)",
       W, H, fontsize=5.0, color=S.MUTED)

axd = S.axes_mm(fig, 99.0, YC + 11.8, 32.5, 39.4, W, H)
axe = S.axes_mm(fig, 146.5, YC + 11.8, 31.5, 39.4, W, H)

for t, mk, col, lab in (("ICARUS", "o", IC_MAIN, "ICARUS2"), ("FoldMason", "D", FM_REF, "FoldMason")):
    ks = SPEED[t]
    x = np.array([k[0] for k in ks])
    wall = np.array([best[k][t][0] for k in ks])
    mem = np.array([best[k][t][1] for k in ks])
    us = sorted(set(x))
    for a_, v in ((axd, wall), (axe, mem)):
        med = [np.median(v[x == u]) for u in us]
        a_.plot(us, med, color=col, lw=0.95, zorder=2, alpha=0.95)
        a_.plot(x, v, mk, ms=2.8 if mk == "o" else 2.5, color=col, mec="white", mew=0.35, ls="none", zorder=3)

# Coloured line+marker swatches next to dark-ink legend labels in upper-left of d and e
for a_ in (axd, axe):
    tr_a = a_.transAxes
    for idx_l, (lab_l, col_l, mk_l, bld_l) in enumerate((("FoldMason", FM_REF, "D", False),
                                                         ("ICARUS2", IC_MAIN, "o", True))):
        yy_l = 0.92 - idx_l * 0.115
        a_.plot([0.04, 0.19], [yy_l, yy_l], color=col_l, lw=1.0, transform=tr_a, zorder=6)
        a_.plot([0.115], [yy_l], mk_l, ms=2.6 if mk_l == "o" else 2.3, color=col_l,
                mec="white", mew=0.3, ls="none", transform=tr_a, zorder=7)
        a_.text(0.23, yy_l, lab_l, transform=tr_a, fontsize=5.0,
                fontweight="bold" if bld_l else "normal",
                color=S.INK if bld_l else S.INK2, va="center", ha="left")

# 100k endpoint range callouts in neutral dark ink
axd.text(140000, 11.5, "32–87 s", fontsize=5.0, color=S.INK, fontweight="bold", ha="right", va="top")
axd.text(140000, 1060.0, "278–718 s", fontsize=5.0, color=S.INK2, ha="right", va="bottom")

axe.text(140000, 0.19, "0.29–0.52 GB", fontsize=5.0, color=S.INK, fontweight="bold", ha="right", va="top")
axe.text(140000, 15.5, "9.5–10.8 GB", fontsize=5.0, color=S.INK2, ha="right", va="bottom")

for a_, yl, ylim, yt, ytl in (
    (axd, "Wall-clock time (s)", (0.02, 2900), [0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1,000"]),
    (axe, "Peak memory (GB)", (0.008, 40), [0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"]),
):
    a_.set_xscale("log")
    a_.set_yscale("log")
    a_.set_xlim(4, 2.2e5)
    a_.spines["bottom"].set_bounds(4, 1.0e5)
    a_.xaxis.set_major_locator(FixedLocator([10, 100, 1000, 10000, 100000]))
    a_.set_xticklabels(["10", "100", "1k", "10k", "100k"])
    a_.xaxis.set_minor_locator(NullLocator())
    a_.set_ylim(*ylim)
    a_.yaxis.set_major_locator(FixedLocator(yt))
    a_.set_yticklabels(ytl)
    a_.yaxis.set_minor_locator(NullLocator())
    a_.set_ylabel(yl)
    a_.set_xlabel("Structures in family", labelpad=2.0)

# ================================================================== f & g: two examples
import fig5_examples  # noqa: E402

fig5_examples.draw(fig, W, H, 115.2, ROWS, {
    "ICARUS": IC_MAIN, "ICARUS (star)": IC_STAR, "ICARUS_DARK": IC_DARK, "FoldMason": FM_REF,
    "FoldMason plain": FM_STD, "US-align": US_COL, "mTM-align": MTM_COL})

S.save(fig, "fig5")
C.write_values("fig5", ROWS)
print("Saved fig5.{pdf,png} successfully.")
