#!/usr/bin/env python3
"""Supplementary Fig. 1 (RepeatsDB analogous repeats) for ICARUS2 (v2.21.0).

Draws paper/figures/out/ed/ed3_repeats.{pdf,png,_preview.png} directly using nmstyle
from report/values/repeatsdb.tsv (read-only) and writes paper/figures/out/ed3_repeats_values.tsv
via v221common.write_values, matching the house style of ed1_standard.pdf.
"""
import csv
import os
from pathlib import Path

import nmstyle as S
import v221common as C

HERE = Path(__file__).resolve().parent
R = Path(S.ROOT)
P_TSV = R / "report" / "values" / "repeatsdb.tsv"
OUT_ED = Path(S.OUT) / "ed"
OUT_ED.mkdir(parents=True, exist_ok=True)

FLEX_TOOLS = {"TM-align -cp", "KPAX flexible", "FATCAT flexible", "US-align -mm 7"}


def display_name(prog):
    return "ICARUS2" if prog == "ICARUS" else prog


def load_repeats():
    raw_rows = list(csv.DictReader(open(P_TSV), delimiter="\t"))
    by_gm = {}
    pair_counts = {}
    for r in raw_rows:
        g = r["group"]
        m = r["measure"]
        pair_counts[g] = r["pairs"]
        by_gm.setdefault((g, m), []).append((
            r["program"],
            float(r["mean"]),
            float(r["low"]) if r["low"] else None,
            float(r["high"]) if r["high"] else None,
        ))
    return raw_rows, by_gm, pair_counts


def draw_panel(fig, x, y, letter, title, rows, xlabel, W, H, w_lab=32.5, w_plot=43.5, h_plot=49.0):
    rows_sorted = sorted(rows, key=lambda t: -t[1])
    S.letter(fig, x, y, letter, W, H)
    S.note(fig, x + 4.0, y + 0.2, title, W, H, fontsize=6.3, fontweight="bold", color=S.INK)

    ax = S.axes_mm(fig, x + w_lab, y + 5.6, w_plot, h_plot, W, H)
    n = len(rows_sorted)
    for i, (prog, mean, lo, hi) in enumerate(rows_sorted):
        yy = n - 1 - i
        is_ic = (prog == "ICARUS")
        col = S.ICARUS if is_ic else (S.GREYS[0] if prog in FLEX_TOOLS else S.OTHER)
        if lo is not None and hi is not None:
            ax.plot([lo, hi], [yy, yy], color=col, lw=0.85, solid_capstyle="butt", zorder=2)
        ax.plot(
            [mean], [yy], "o",
            ms=3.5 if is_ic else 3.0,
            color=col, mec="white", mew=0.35, zorder=3,
        )
        ax.text(
            102.8, yy, f"{mean:.1f}",
            fontsize=5.3, va="center", ha="left", clip_on=False,
            color=S.INK if is_ic else S.INK2,
            fontweight="bold" if is_ic else "normal",
        )

    ax.set_yticks(range(n))
    ax.set_yticklabels([display_name(r[0]) for r in rows_sorted][::-1], fontsize=5.4)
    for tick, r in zip(ax.get_yticklabels(), rows_sorted[::-1]):
        if r[0] == "ICARUS":
            tick.set_fontweight("bold")
            tick.set_color(S.INK)
        else:
            tick.set_color(S.INK2)
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.65, n - 0.35)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="x", labelsize=5.3)
    ax.set_xlabel(xlabel, fontsize=6.0, labelpad=2.4)
    ax.grid(False)
    return ax


def main():
    raw_rows, by_gm, pair_counts = load_repeats()

    W, H = 180.0, 138.0
    fig = S.figure(W, H)

    unit_label = "Repeat units superposed in order (%)"
    tm_label = "TM-score (×100, shorter chain)"

    specs = [
        ("a", 1.0,  2.0,  f"Same fold, two superfamilies ({pair_counts['same fold']} pairs)",
         by_gm[("same fold", "units_in_order")], unit_label),
        ("b", 92.0, 2.0,  f"Same topology, two folds ({pair_counts['same topology']} pairs)",
         by_gm[("same topology", "units_in_order")], unit_label),
        ("c", 1.0,  71.0, f"Same fold, two superfamilies ({pair_counts['same fold']} pairs)",
         by_gm[("same fold", "tm")], tm_label),
        ("d", 92.0, 71.0, f"Same topology, two folds ({pair_counts['same topology']} pairs)",
         by_gm[("same topology", "tm")], tm_label),
    ]

    for letter, x, y, title, rows, xlabel in specs:
        draw_panel(fig, x, y, letter, title, rows, xlabel, W, H)

    fig.savefig(OUT_ED / "ed3_repeats.pdf")
    fig.savefig(OUT_ED / "ed3_repeats.png", dpi=600)
    fig.savefig(OUT_ED / "ed3_repeats_preview.png", dpi=200)

    pan_map = {
        ("same fold", "units_in_order"): "a",
        ("same topology", "units_in_order"): "b",
        ("same fold", "tm"): "c",
        ("same topology", "tm"): "d",
    }
    out_rows = []
    for r in raw_rows:
        k = (r["group"], r["measure"])
        if k in pan_map:
            out_rows.append((
                pan_map[k],
                f"{r['group']} | {r['measure']} | {r['program']}",
                r["mean"],
                r["low"],
                r["high"],
                str(P_TSV),
                f"group={r['group']} measure={r['measure']} program={r['program']}",
            ))
    C.write_values("ed3_repeats", out_rows)
    print(f"Saved ed3_repeats.{{pdf,png,_preview.png}} ({W} x {H} mm)", flush=True)


if __name__ == "__main__":
    main()
