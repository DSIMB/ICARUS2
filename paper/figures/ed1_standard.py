#!/usr/bin/env python3
"""Extended Data Fig. 1 for ICARUS 2.21.0 (copy of figures_src/ed1_standard.py, 2026-12-01): every program on the eight
standard sets, from data/v221_rerun/two_structures/values_v221.tsv; "ICARUS 2" in the labels; printed values are
full-precision means of the per-pair files (v221common.precise_two) where the aggregation is plain (all eight sets).
Writes paper/figures/out/ed/ed1_standard.{pdf,png} and paper/figures/out/ed1_standard_values.tsv.

Was: Figure 2: aligning two structures, every program, ICARUS 2.10.0.

Source: data/paper_2100/pairwise/values_2100.tsv (ICARUS rows rerun with 2.10.0, identical to the earlier runs
pair by pair; competitor rows unchanged). Program-to-row mapping as report/build.py (TWO).
Writes ../figures_main/fig2.{pdf,png} and fig2_values.tsv.
"""
import csv
import os

import nmstyle as S

SRC = os.path.join(S.ROOT, "data", "v221_rerun", "two_structures", "values_v221.tsv")   # ICARUS 2.21.0 rows; competitors unchanged
import v221common as C
TWO = [('ICARUS', 'ICARUS', None),
       ('TM-align', 'TM-align', None),
       ('TM-align -cp', {'standard': 'TM-align -cp', 'capability': 'TM-align -cp superposition'},
        {'standard': 'TM-align -cp native pairs', 'capability': 'TM-align -cp'}),
       ('US-align', 'US-align', None),
       ('US-align -mm 7', 'US-align -mm 7', 'US-align -mm 7 native pairs'),
       ('KPAX', 'KPAX', None), ('KPAX flexible', 'KPAX flexible', None),
       ('FATCAT rigid', 'FATCAT rigid', None), ('FATCAT flexible', 'FATCAT flexible', None),
       ('Foldseek', 'Foldseek (3Di+AA)', 'Foldseek (3Di+AA) native pairs'),
       ('Foldseek (TM mode)', 'Foldseek (TM-align mode)', 'Foldseek (TM-align mode) native pairs'),
       ('LoL-align', 'LoL-align', 'LoL-align native pairs'),
       ('DALI', 'DALI', 'DALI native pairs'),
       ('Reseek', 'Reseek', 'Reseek native pairs')]
v = {}
for r in csv.DictReader(open(SRC), delimiter="\t"):
    v[(r["group"], r["set"], r["program"])] = r


def table(group, key):
    out = []
    for name, row, own in TWO:
        rk = row[group] if isinstance(row, dict) else row
        ok = own[group] if isinstance(own, dict) else own
        r = v.get((group, key, rk))
        o = v.get((group, key, ok)) if ok else None
        if r is None:
            continue
        out.append((name, float(r["mean_pct"]), float(r["low"]) if r["low"] else None,
                    float(r["high"]) if r["high"] else None, float(o["mean_pct"]) if o else None, r["n"], r["unit"]))
    return sorted(out, key=lambda t: -t[1])


W, H = 180.0, 122.0
fig = S.figure(W, H)
VALUES = []
PRINTED = []


def panel(x, y, letter, title, sub, group, key, w_lab=18.5, w_plot=19.0, h=46.0, xlim=(0, 100)):
    rows = table(group, key)
    S.letter(fig, x, y, letter, W, H)
    S.note(fig, x + 3.6, y + 0.15, title, W, H, fontsize=6.3, fontweight="bold")
    S.note(fig, x + 3.6, y + 3.0, sub, W, H, fontsize=5.2, color=S.INK2)
    ax = S.axes_mm(fig, x + w_lab, y + 6.4, w_plot, h, W, H)
    n = len(rows)
    for i, (name, m, lo, hi, own, nn, unit) in enumerate(rows):
        yy = n - 1 - i
        col = S.ICARUS if name == "ICARUS" else (S.GREYS[0] if name in ("TM-align -cp", "KPAX flexible",
                                                                        "FATCAT flexible", "US-align -mm 7")
                                                 else S.OTHER)
        if lo is not None:
            ax.plot([lo, hi], [yy, yy], color=col, lw=0.8, zorder=2)
        ax.plot([m], [yy], "o", ms=3.0 if name != "ICARUS" else 3.4, color=col, mec="white", mew=0.35, zorder=3)
        if own is not None:
            ax.plot([own], [yy], "o", ms=2.8, mfc="white", mec=col, mew=0.6, zorder=2.5)
        rk = [t[1] for t in TWO if t[0] == name][0]
        pr = C.precise_two(v, group, key, rk[group] if isinstance(rk, dict) else rk)
        PRINTED.append((letter, key, name, pr[0] if pr else m, pr[1] if pr else SRC,
                        pr[2] if pr else "table value (2 decimals)"))
        ax.text(xlim[1] + 3, yy, "%.1f" % (pr[0] if pr else m), fontsize=5.0, va="center", ha="left", clip_on=False,
                color=S.INK if name == "ICARUS" else S.INK2, fontweight="bold" if name == "ICARUS" else "normal")
        VALUES.append((letter, key, name, m, lo, hi, own if own is not None else "", nn, unit))
    ax.set_yticks(range(n))
    ax.set_yticklabels([("ICARUS2" if r[0] == "ICARUS" else r[0]) for r in rows][::-1], fontsize=5.2)
    for t in ax.get_yticklabels():
        if t.get_text() == "ICARUS2":
            t.set_fontweight("bold")
            t.set_color(S.INK)
    ax.tick_params(axis="y", length=0, pad=1.0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(*xlim)
    ax.set_xticks([0, 50, 100])
    ax.tick_params(axis="x", labelsize=5.0)
    return ax



pw = 45.0
std = [("a", "RIPC", "40 pairs, 23 with a reference", "RIPC"),
       ("b", "SISYPHUS", "108 pairs", "SISYPHUS"),
       ("c", "MALIDUP", "241 pairs", "MALIDUP"),
       ("d", "MALISAM", "130 pairs", "MALISAM"),
       ("e", "MALIDUP-ns", "non-sequential; 241 pairs", "MALIDUP-ns"),
       ("f", "MALISAM-ns", "non-sequential; 130 pairs", "MALISAM-ns"),
       ("g", "MALIDUP, hinge 25°", "235 pairs", "MALIDUP hinge 25"),
       ("h", "MALIDUP, hinge 45°", "235 pairs", "MALIDUP hinge 45")]
for k, (L, t, sub, key) in enumerate(std):
    row, col = divmod(k, 4)
    panel(1.0 + col * pw, 2.0 + row * 60.0, L, t, sub, "standard", key, h=44.0)
for row in range(2):
    fig.text(91.0 / W, 1 - (57.8 + row * 60.0) / H, "reference residue pairs found (%)", fontsize=5.8, ha="center")
os.makedirs(os.path.join(S.OUT, "ed"), exist_ok=True)
fig.savefig(os.path.join(S.OUT, "ed", "ed1_standard.pdf"))
fig.savefig(os.path.join(S.OUT, "ed", "ed1_standard.png"), dpi=600)
fig.savefig(os.path.join(S.OUT, "ed", "ed1_standard_preview.png"), dpi=200)
OUT_ROWS = []
for (pan, key, name, m, lo, hi, own, nn, unit) in VALUES:
    OUT_ROWS.append((pan, key + " | " + name, m, "" if lo is None else lo, "" if hi is None else hi, SRC,
                     "group/set/program=standard/%s/%s" % (key, name)))
    if own != "":
        OUT_ROWS.append((pan, key + " | " + name + " (own alignment)", own, "", "", SRC, "native pairs row of %s/%s" % (key, name)))
for pan, key, name, val, src, rule in PRINTED:
    OUT_ROWS.append((pan + " printed", key + " | " + name, val, "", "", src, rule))
C.write_values("ed1_standard", OUT_ROWS)
print("ok", len(VALUES))
