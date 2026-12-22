#!/usr/bin/env python3
"""Extended Data Fig. 10 (fig7.{pdf,png,_preview.png}, NRJ final artwork specification):
28-benchmark summary heatmap across all programs.

Source: report/values/figs_v221.tsv (v2.21.0 + Batch 5 verified 'glance' rows).
Writes fig7.{pdf,png}, fig7_preview.png, fig7_values.tsv, and fig7_summary.txt.
"""
import collections
import os

from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

import nmstyle as S
import v221common as C

SRC = os.path.join(S.ROOT, "report", "values", "figs_v221.tsv")
COLMAP = {
    "rep:same fold": "repeatsdb:same fold",
    "rep:same topology": "repeatsdb:same topology",
    "clean:swissprot": "clean:swissprot:other folds",
}
DEFAULT_COLS = {
    "clean:h2:all queries",
    "clean:h2:300 queries",
    "clean:h1_domains:all queries",
    "clean:h1_chains:all queries",
    "clean:swissprot",
}

glance = {}
for line in open(SRC):
    f = line.rstrip("\n").split("\t")
    if f[0] == "glance":
        glance[(f[2], f[1])] = float(f[3])

# ------------------------------------------------------------------ columns (28 benchmarks, 2 super-groups)
BLOCKS = [
    # Super-group 0: Pairwise alignment (14 benchmarks)
    {
        "super": 0,
        "sub": None,
        "gap_after": 0.95,
        "cols": [
            ("capability:BAliBASE 8", "BAliBASE 8*", "domain order", "C"),
            ("capability:Conformations", "Conformations*", "two states", "C"),
            ("capability:HOMSTRAD-cp", "HOMSTRAD-cp*", "synthetic CP", "D"),
            ("capability:CP-seq", "CP-seq*", "natural CP", "C"),
            ("rep:same fold", "RepeatsDB*", "same fold", "D"),
            ("rep:same topology", "RepeatsDB*", "same topology", "D"),
        ],
    },
    {
        "super": 0,
        "sub": None,
        "gap_after": 2.9,
        "cols": [
            ("standard:RIPC", "RIPC", "", "D"),
            ("standard:SISYPHUS", "SISYPHUS", "", "M"),
            ("standard:MALIDUP", "MALIDUP", "", "D"),
            ("standard:MALIDUP-ns", "MALIDUP-ns", "non-sequential", "D"),
            ("standard:MALIDUP hinge 25", "MALIDUP", "bent 25°", "D"),
            ("standard:MALIDUP hinge 45", "MALIDUP", "bent 45°", "D"),
            ("standard:MALISAM", "MALISAM", "", "D"),
            ("standard:MALISAM-ns", "MALISAM-ns", "non-sequential", "D"),
        ],
    },
    # Super-group 1: Database search (14 benchmarks)
    {
        "super": 1,
        "sub": "Domain databases (10)",
        "gap_after": 1.65,
        "cols": [
            ("clean:h2:all queries", "PDB-test-5k*", "all queries", "D"),
            ("clean:h2:300 queries", "PDB-test-5k*", "300 queries", "D"),
            ("clean:h1_domains:all queries", "AF-dom-test-8k*", "8k domains", "D"),
            ("scope40:superfamily", "SCOPe40", "superfamily", "D"),
            ("scope40:fold", "SCOPe40", "fold", "D"),
            ("scope40:metafold", "SCOPe40", "metafold", "D"),
            ("scop40_sample:superfamily", "SCOP40 sample", "superfamily", "D"),
            ("scop40_sample:fold", "SCOP40 sample", "fold", "D"),
            ("partA:headline", "PDB-2025", "all domains", "D"),
            ("partA:clean", "PDB-2025", "consensus", "D"),
        ],
    },
    {
        "super": 1,
        "sub": "Full-chain & mixed (4)",
        "gap_after": 0.0,
        "cols": [
            ("clean:h1_chains:all queries", "AF-test-2k*", "2k chains", "C"),
            ("partB:other folds", "AlphaFold 99k", "FP in other fold", "M"),
            ("partB:look-alikes", "AlphaFold 99k", "FP incl. analogs", "M"),
            ("clean:swissprot", "Swiss-Prot", "546k models", "M"),
        ],
    },
]

SUPER_TITLES = {
    0: "Pairwise alignment (14 benchmarks)",
    1: "Database search (14 benchmarks)",
}

PROGS = [
    "ICARUS", "ICARUS --sensitive", "LoL-align", "Foldseek", "Reseek", "DALI",
    "TM-align", "TM-align -cp", "US-align", "US-align -mm 7",
    "KPAX", "KPAX flexible", "FATCAT rigid", "FATCAT flexible",
]
SHOWN = {
    "ICARUS": "ICARUS2 (exhaustive)",
    "ICARUS --sensitive": "ICARUS2 (indexed, default)",
}

# White background + coloured outline + neutral dark ink (#1a1a1a) bold letters (zero coloured text)
UNIT_STYLE = {
    "D": ("#ffffff", "#1f8a78", S.INK, "domains"),
    "C": ("#ffffff", "#c8741e", S.INK, "full chains"),
    "M": ("#ffffff", "#7a54a8", S.INK, "mixed (domains + chains)"),
}

cols = [c for blk in BLOCKS for c in blk["cols"]]
assert len(cols) == 28

CELL = {}
for p in PROGS:
    for k, _, _, _ in cols:
        if p == "ICARUS --sensitive" and k not in DEFAULT_COLS:
            continue
        v = glance.get((p, COLMAP.get(k, k)))
        if v is not None:
            CELL[(p, k)] = {"value": v}

for k, _, _, _ in cols:
    have = [CELL[(p, k)]["value"] for p in PROGS if (p, k) in CELL]
    bst = max(have)
    for p in PROGS:
        if (p, k) in CELL:
            CELL[(p, k)]["best"] = bst
            CELL[(p, k)]["gap"] = bst - CELL[(p, k)]["value"]

# ------------------------------------------------------------------ geometry (mm)
W = 180.0
X0, CW = 33.2, 4.22
Y_SUPER = 5.4
Y_SUB = 10.2
LAB_BOTTOM = 31.4
BADGE_Y = 32.5
BADGE_H = 3.15
Y0 = BADGE_Y + BADGE_H + 1.45
RH, RULE = 4.10, 1.55
KEY_H = 19.8
H = Y0 + len(PROGS) * RH + RULE + KEY_H

fig = S.figure(W, H)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")

colx = {}
x = X0
sub_spans = []
super_spans = {}
for blk in BLOCKS:
    a = x
    for c in blk["cols"]:
        colx[c[0]] = x
        x += CW
    b = x
    if blk["sub"]:
        sub_spans.append((blk["sub"], a, b))
    sid = blk["super"]
    if sid not in super_spans:
        super_spans[sid] = [a, b]
    else:
        super_spans[sid][1] = b
    x += blk["gap_after"]
MAP_R = x


def rowy(i):
    return Y0 + i * RH + (RULE if i >= 2 else 0.0)


cmap = LinearSegmentedColormap.from_list("gap", ["#15437c", "#2a78d6", "#7cb1ee", "#cae1fb", "#f1f6fd"])
EMPTY = "#f1f0ec"


def lum(c):
    r, g, b = to_rgb(c)
    f = lambda u: u / 12.92 if u <= 0.03928 else ((u + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


# ------------------------------------------------------------------ super-group & sub-group brackets
for sid, (a, b) in super_spans.items():
    ax.add_line(Line2D([a + 0.35, a + 0.35, b - 0.35, b - 0.35],
                       [Y_SUPER + 1.05, Y_SUPER, Y_SUPER, Y_SUPER + 1.05],
                       color=S.INK, lw=0.75, solid_capstyle="butt", solid_joinstyle="miter"))
    ax.text((a + b) / 2, Y_SUPER - 1.0, SUPER_TITLES[sid], ha="center", va="bottom",
            fontsize=5.9, fontweight="bold", color=S.INK)

for sub_lbl, a, b in sub_spans:
    ax.add_line(Line2D([a + 0.35, a + 0.35, b - 0.35, b - 0.35],
                       [Y_SUB + 0.85, Y_SUB, Y_SUB, Y_SUB + 0.85],
                       color=S.INK2, lw=0.5, solid_capstyle="butt", solid_joinstyle="miter"))
    ax.text((a + b) / 2, Y_SUB - 0.75, sub_lbl, ha="center", va="bottom",
            fontsize=5.0, fontweight="normal", color=S.INK2)

# Subtle vertical divider between Pairwise (14) and Database search (14)
sep_x = (super_spans[0][1] + super_spans[1][0]) / 2
ax.add_line(Line2D([sep_x, sep_x], [BADGE_Y - 0.2, rowy(len(PROGS) - 1) + RH + 0.2],
                   color="#d8d6d0", lw=0.55, ls="--", zorder=0))

# ------------------------------------------------------------------ rotated column names (>= 5.0 pt)
for k, l1, l2, _ in cols:
    cx = colx[k] + CW / 2
    if l2:
        ax.text(cx - 0.88, LAB_BOTTOM, l1, rotation=90, rotation_mode="anchor", ha="left", va="center",
                fontsize=5.1, color=S.INK)
        ax.text(cx + 0.92, LAB_BOTTOM, l2, rotation=90, rotation_mode="anchor", ha="left", va="center",
                fontsize=5.0, color=S.INK2)
    else:
        ax.text(cx, LAB_BOTTOM, l1, rotation=90, rotation_mode="anchor", ha="left", va="center",
                fontsize=5.1, color=S.INK)

# ------------------------------------------------------------------ 1-row structural-unit badge strip (D / C / M)
ax.text(X0 - 3.3, BADGE_Y + BADGE_H / 2 + 0.05, "Structural unit", ha="right", va="center",
        fontsize=5.0, color=S.INK2, style="italic")
for k, l1, l2, ucode in cols:
    cx = colx[k]
    bg, ec, fg, _ = UNIT_STYLE[ucode]
    pill = FancyBboxPatch((cx + 0.38, BADGE_Y + 0.15), CW - 0.76, BADGE_H - 0.30,
                          boxstyle="round,pad=0.0,rounding_size=0.55",
                          facecolor=bg, edgecolor=ec, linewidth=0.65, zorder=3)
    ax.add_patch(pill)
    ax.text(cx + CW / 2, BADGE_Y + BADGE_H / 2 + 0.06, ucode, ha="center", va="center",
            fontsize=5.0, fontweight="bold", color=fg, zorder=4)

# ------------------------------------------------------------------ heatmap cells
ROWS = []
PAD = 0.21
for i, p in enumerate(PROGS):
    y = rowy(i)
    for k, l1, l2, ucode in cols:
        cx = colx[k]
        r = CELL.get((p, k))
        if r is None:
            ax.add_patch(Rectangle((cx + PAD, y + PAD), CW - 2 * PAD, RH - 2 * PAD, fc=EMPTY, ec="none"))
            continue
        val, bst, gap = float(r["value"]), float(r["best"]), float(r["gap"])
        fc = cmap(min(gap, 30.0) / 30.0)
        is_best = gap == 0.0
        ax.add_patch(Rectangle((cx + PAD, y + PAD), CW - 2 * PAD, RH - 2 * PAD, fc=fc,
                               ec=S.INK if is_best else "none", lw=0.72 if is_best else 0,
                               zorder=2 if is_best else 1))
        ax.text(cx + CW / 2, y + RH / 2 + 0.07, "%.0f" % val, ha="center", va="center", fontsize=5.0,
                color="white" if lum(fc) < 0.22 else S.INK, fontweight="bold" if is_best else "normal", zorder=3)
        ROWS.append(("map", "%s | %s" % (SHOWN.get(p, p), (l1 + ", " + l2) if l2 else l1), val, "", "", SRC,
                     "row=glance column=%s program=%s unit=%s" % (COLMAP.get(k, k), p, ucode)))

# ------------------------------------------------------------------ row labels (neutral dark ink), ICARUS2 markers, horizontal rule
for i, p in enumerate(PROGS):
    y = rowy(i) + RH / 2
    ic = p.startswith("ICARUS")
    ax.text(X0 - 3.3, y, SHOWN.get(p, p), ha="right", va="center", fontsize=5.3,
            fontweight="bold" if ic else "normal",
            color=S.INK if ic else S.INK2)

yr = Y0 + 2 * RH + RULE / 2
ax.add_line(Line2D([2.2, MAP_R], [yr, yr], color=S.INK2, lw=0.55))
ax.plot([X0 - 1.85], [rowy(0) + RH / 2], "o", ms=3.0, color=S.ICARUS, mec="white", mew=0.35)
ax.plot([X0 - 1.85], [rowy(1) + RH / 2], "s", ms=2.7, mfc="white", mec=S.ICARUS, mew=0.75)

# ------------------------------------------------------------------ right margin: within 1 point of the best
MX = MAP_R + 2.3
cnt = collections.OrderedDict()
for p in PROGS:
    have = [CELL[(p, k)] for k, _, _, _ in cols if (p, k) in CELL]
    cnt[p] = (sum(float(r["gap"]) <= 1.0 for r in have), len(have))

for j, line in enumerate(["within 1 pt", "of the best", "(of sets run)"][::-1]):
    ax.text(MX, LAB_BOTTOM - j * 2.25, line, ha="left", va="bottom", fontsize=5.0,
            color=S.INK if j == 2 else S.INK2, fontweight="bold" if j == 2 else "normal")

BARW = 6.6
for i, p in enumerate(PROGS):
    y = rowy(i) + RH / 2
    n, m = cnt[p]
    ax.add_patch(Rectangle((MX, y - 0.72), BARW * m / 28.0, 1.44, fc="#e4e2dd", ec="none"))
    ax.add_patch(Rectangle((MX, y - 0.72), BARW * n / 28.0, 1.44,
                           fc=S.ICARUS if p.startswith("ICARUS") else S.INK2, ec="none"))
    ax.text(MX + BARW + 0.85, y, "%d of %d" % (n, m), ha="left", va="center", fontsize=5.0,
            color=S.INK if p.startswith("ICARUS") else S.INK2,
            fontweight="bold" if p.startswith("ICARUS") else "normal")

# ------------------------------------------------------------------ bottom key row 1: color scale + cell key + unit badges
KX = 4.0
KY = rowy(len(PROGS) - 1) + RH + 3.0
NSEG = 30
KW = 26.0
for t in range(NSEG):
    ax.add_patch(Rectangle((KX + t * KW / NSEG, KY), KW / NSEG + 0.02, 2.3,
                           fc=cmap((t + 0.5) / NSEG), ec="none"))
for v in (0, 10, 20, 30):
    xx = KX + KW * v / 30.0
    ax.add_line(Line2D([xx, xx], [KY + 2.3, KY + 2.85], color=S.INK2, lw=0.45))
    ax.text(xx, KY + 3.25, "≥ 30" if v == 30 else str(v), ha="center", va="top", fontsize=5.0, color=S.INK2)
ax.text(KX + KW + 1.5, KY + 1.15, "points behind\ncolumn best", ha="left", va="center",
        fontsize=5.0, color=S.INK, linespacing=1.08)

k2 = KX + KW + 19.0
ax.add_patch(Rectangle((k2, KY - 0.35), CW - 2 * PAD, RH - 2 * PAD, fc=cmap(0.0), ec=S.INK, lw=0.72))
ax.text(k2 + (CW - 2 * PAD) / 2, KY - 0.35 + (RH - 2 * PAD) / 2 + 0.07, "84", ha="center", va="center",
        fontsize=5.0, color="white", fontweight="bold")
ax.text(k2 + CW + 0.7, KY + 1.15, "column best", ha="left", va="center", fontsize=5.0, color=S.INK)

k3 = k2 + 19.6
ax.add_patch(Rectangle((k3, KY - 0.35), CW - 2 * PAD, RH - 2 * PAD, fc=EMPTY, ec="none"))
ax.text(k3 + CW + 0.7, KY + 1.15, "not run (cost) or\nnot applicable", ha="left", va="center", fontsize=5.0,
        color=S.INK, linespacing=1.08)

# Structural-unit badge legend inline on right of key row 1
ux = k3 + 25.4
for ucode, ulabel, step in (("D", "domains", 16.8), ("C", "full chains", 19.4), ("M", "mixed (D+C)", 22.8)):
    bg, ec, fg, _ = UNIT_STYLE[ucode]
    ax.add_patch(FancyBboxPatch((ux, KY - 0.25), 3.5, 2.8,
                                boxstyle="round,pad=0.0,rounding_size=0.5",
                                facecolor=bg, edgecolor=ec, linewidth=0.65))
    ax.text(ux + 1.75, KY + 1.20, ucode, ha="center", va="center", fontsize=5.0, fontweight="bold", color=fg)
    ax.text(ux + 4.3, KY + 1.15, ulabel, ha="left", va="center", fontsize=5.0, color=S.INK)
    ux += step

ax.text(ux + 1.4, KY + 1.15, "* held-out test set", ha="left", va="center", fontsize=5.0,
        fontweight="bold", color=S.INK2)

# ------------------------------------------------------------------ bottom key row 2: concise row clarification
FY = KY + 7.6
ax.text(KX, FY,
        "Row 1, ICARUS2 (exhaustive): pairwise aligner on pairwise sets; --exhaustive search on database sets.  "
        "Row 2, ICARUS2 (indexed, default): constellation index on the 5 large database sets.\n"
        "CP, circular permutation; FP, false positive. Structural-unit badges mark evaluated units "
        "(D, domains; C, full-length chains; M, domain + chain queries against full chains or mixed sets).",
        ha="left", va="top", fontsize=5.0, color=S.INK2, linespacing=1.25)

S.save(fig, "fig7")

# ------------------------------------------------------------------ counts and summary
for p, (n, m) in cnt.items():
    ROWS.append(("right", "%s | columns within 1 point of the best" % SHOWN.get(p, p), n, "", m, SRC,
                 "computed from drawn cells (high = columns run)"))

lines = []
icrows = ("ICARUS", "ICARUS --sensitive")
first = near = 0
worst = (0.0, "")
first_io = near_io = 0
worst_io = (0.0, "")
for k, l1, l2, ucode in cols:
    name = (l1 + ", " + l2) if l2 else l1
    have = {p: CELL[(p, k)]["value"] for p in PROGS if (p, k) in CELL}
    bst = max(have.values())
    ic = max(have[p] for p in icrows if p in have)
    gap = bst - ic
    best_p = max(have, key=lambda p: have[p])
    lines.append("%-44s [%s] ICARUS2(best) %7.3f best %7.3f (%s) gap %6.3f" % (name, ucode, ic, bst, best_p, gap))
    if gap <= 1e-12:
        first += 1
    elif gap <= 2.0:
        near += 1
    if gap > worst[0]:
        worst = (gap, name)
    gio = bst - have["ICARUS"]
    if gio <= 1e-12:
        first_io += 1
    elif gio <= 2.0:
        near_io += 1
    if gio > worst_io[0]:
        worst_io = (gio, name)

lines.append("columns %d; ICARUS2 (best of its two rows) highest in %d; within 2 points (not highest) in %d; "
             "largest gap behind best %.2f points (%s)" % (len(cols), first, near, worst[0], worst[1]))
lines.append("ICARUS2 (exhaustive) row alone: highest in %d; within 2 points (not highest) in %d; "
             "largest gap %.2f points (%s)" % (first_io, near_io, worst_io[0], worst_io[1]))
for p, (n, m) in cnt.items():
    lines.append("%-28s within 1 point of the best: %d of %d" % (SHOWN.get(p, p), n, m))

open(os.path.join(S.OUT, "fig7_summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines[-16:]))
C.write_values("fig7", ROWS)
print("Saved fig7.{pdf,png}, fig7_summary.txt, fig7_values.tsv successfully.")
