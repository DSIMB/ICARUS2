#!/usr/bin/env python3
"""Supplementary Fig. 3: cost and sensitivity of the two-pass exhaustive search.

Sources (all 2.10.0, binary icarus-a797c3b80): data/paper_2100/speed/task1/run_25595/*.time (job 25595, one node
held whole, Intel Xeon w5-3435X, 32 threads; 200 SCOPe40 queries x 11,211 domains; ABBA order) and
data/paper_2100/speed/task1/sensitivity.tsv (metafold rule, paired query bootstrap, 2,000 draws, seed 20261103).
Writes paper/figures/out/ed/s4_two_pass.{pdf,png,_preview.png} and paper/figures/out/ed/s4_values.tsv.
"""
import csv
import os
import re

from matplotlib.lines import Line2D
import numpy as np

import nmstyle as S

R = S.ROOT
T1 = os.path.join(R, "data", "paper_2100", "speed", "task1")
DST = os.path.join(S.OUT, "ed")
os.makedirs(DST, exist_ok=True)

W, H = 180.0, 60.0
fig = S.figure(W, H)
VALUES = []


def cpu_wall(name):
    txt = open(os.path.join(T1, "run_25595", name + ".time")).read()
    wall, user, sys_ = (float(x) for x in re.findall(r"([0-9.]+) s", txt)[:3])
    return user + sys_, wall


runs = {"single": ["single_1", "single_2"], "two": ["two_1", "two_2"], "light": ["light_1"]}
cpu = {k: [cpu_wall(n)[0] / 3600.0 for n in v] for k, v in runs.items()}
label = {
    "single": "One full pass\n(--single-pass)",
    "two": "Two passes\n(default)",
    "light": "Light pass\nalone",
}
col = {"single": S.GREYS[1], "two": S.ICARUS, "light": S.ICARUS_L}
mk_map = {"single": "s", "two": "o", "light": "^"}

# ------------------------------------------------------------------ a: CPU time
S.letter(fig, 1.0, 2.0, "a", W, H)
S.note(fig, 4.8, 2.2, "CPU time, 2,242,200 pairs", W, H, fontsize=6.4, fontweight="bold", color=S.INK)
axa = S.axes_mm(fig, 12.5, 9.0, 38.0, 38.0, W, H)
order = ["single", "two", "light"]
for i, k in enumerate(order):
    m = float(np.mean(cpu[k]))
    axa.bar([i], [m], width=0.60, color=col[k], lw=0)
    for v in cpu[k]:
        axa.plot([i], [v], "o", ms=2.1, color=S.INK, mec="white", mew=0.3, zorder=3)
    ratio = m / float(np.mean(cpu["single"]))
    axa.text(i, m + 0.45, "%.1f h\n(%.2f)" % (m, ratio), ha="center", va="bottom", fontsize=5.2, color=S.INK)
    for n, (c_, w_) in zip(runs[k], [cpu_wall(n) for n in runs[k]]):
        VALUES.append(("a", n, "CPU hours (user + sys)", "%.3f" % (c_ / 3600.0), "wall s %.2f" % w_))
axa.set_xticks(range(len(order)))
axa.set_xticklabels([label[k] for k in order], fontsize=5.2)
axa.set_ylim(0, 20)
axa.set_yticks([0, 5, 10, 15, 20])
axa.tick_params(axis="y", labelsize=5.4)
axa.set_ylabel("CPU time, user + system (h)", fontsize=6.0)
axa.tick_params(axis="x", length=0, pad=2.2)

# ------------------------------------------------------------------ b: Mean sensitivity
rows = list(csv.reader(open(os.path.join(T1, "sensitivity.tsv")), delimiter="\t"))
mean = {}
diff = {}
section = 1
for r in rows[1:]:
    if not r or not r[0]:
        section = 2
        continue
    if r[0] == "run_a":
        continue
    if section == 1:
        mean[(r[0], r[1])] = float(r[3])
    else:
        diff[(r[0], r[1], r[2])] = (float(r[4]), float(r[5]), float(r[6]), int(r[7]))

levels = ["family", "superfamily", "fold", "metafold"]
level_titles = {"family": "Family", "superfamily": "Superfamily", "fold": "Fold", "metafold": "Metafold"}

S.letter(fig, 56.5, 2.0, "b", W, H)
S.note(fig, 60.3, 2.2, "Mean sensitivity (200 queries)", W, H, fontsize=6.4, fontweight="bold", color=S.INK)
axb = S.axes_mm(fig, 67.5, 9.0, 43.0, 38.0, W, H)
names = {"single": "single_1", "two": "two_1", "light": "light_1"}
for j, k in enumerate(order):
    xs = np.arange(len(levels)) + (j - 1) * 0.22
    ys = [mean[(names[k], lv)] for lv in levels]
    axb.plot(xs, ys, mk_map[k], ms=3.2, color=col[k], mec="white", mew=0.3, zorder=3)
    for lv, y in zip(levels, ys):
        VALUES.append(("b", names[k], lv, "%.4f" % y, ""))
axb.set_xticks(range(len(levels)))
axb.set_xticklabels([level_titles[lv] for lv in levels], fontsize=5.4)
axb.set_ylim(0, 1)
axb.tick_params(axis="y", labelsize=5.4)
axb.set_ylabel("Sensitivity up to first FP", fontsize=6.0)
axb.tick_params(axis="x", length=0, pad=2.2)

leg_x = [65.5, 83.5, 99.5]
leg_txt = {"single": "One full pass", "two": "Two passes", "light": "Light pass"}
for j, k in enumerate(order):
    fig.add_artist(Line2D([(leg_x[j] + 1.1) / W], [1.0 - 55.1 / H], marker=mk_map[k], ms=3.1,
                          color=col[k], mec="white", mew=0.3, ls="none", transform=fig.transFigure))
    S.note(fig, leg_x[j] + 2.8, 54.0, leg_txt[k], W, H, fontsize=5.2, color=S.INK)

# ------------------------------------------------------------------ c: Paired differences
S.letter(fig, 116.5, 2.0, "c", W, H)
S.note(fig, 120.3, 2.2, "Paired difference from one full pass", W, H, fontsize=6.4, fontweight="bold", color=S.INK)
axc = S.axes_mm(fig, 143.0, 9.0, 33.5, 38.0, W, H)
axc.axvline(0, color=S.HAIR, lw=0.6, zorder=1)
ylabels = []
y = 0
for lv in levels[::-1]:
    for k, run in (("light", "light_1"), ("two", "two_1")):
        m, lo, hi, nd = diff[(run, "single_1", lv)]
        axc.plot([lo, hi], [y, y], color=col[k], lw=0.95, solid_capstyle="butt")
        axc.plot([m], [y], mk_map[k], ms=3.1, color=col[k], mec="white", mew=0.3, zorder=3)
        VALUES.append(("c", run + " - single_1", lv, "%.4f" % m,
                       "95%% CI %.4f to %.4f; %d queries differ" % (lo, hi, nd)))
        ylabels.append("%s, %s" % (level_titles[lv], "two passes" if k == "two" else "light pass"))
        y += 1
    y += 0.6

ys = []
yv = 0
for _ in levels[::-1]:
    ys += [yv, yv + 1]
    yv += 2.6
axc.set_yticks(ys)
axc.set_yticklabels(ylabels, fontsize=5.2)
axc.tick_params(axis="y", length=0, pad=1.8)
axc.spines["left"].set_visible(False)
axc.set_xlim(-0.045, 0.02)
axc.set_xticks([-0.04, -0.02, 0, 0.02])
axc.set_xticklabels(["−0.04", "−0.02", "0", "+0.02"], fontsize=5.3)
axc.set_xlabel("Difference in mean sensitivity", fontsize=6.0, labelpad=2.2)

fig.savefig(os.path.join(DST, "s4_two_pass.pdf"))
fig.savefig(os.path.join(DST, "s4_two_pass.png"), dpi=600)
fig.savefig(os.path.join(DST, "s4_two_pass_preview.png"), dpi=200)

with open(os.path.join(DST, "s4_values.tsv"), "w") as f:
    f.write("panel\trun\titem\tvalue\tnote\n")
    for r in VALUES:
        f.write("\t".join(str(v) for v in r) + "\n")
print("ok", len(VALUES))
