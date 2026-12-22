#!/usr/bin/env python3
"""Supplementary Figure 8 (Nature Biotechnology):
General UPGMA family-tree reranking across structural aligners and six search benchmarks.

Panels (180.0 x 178.0 mm, strictly <= 185 mm, Wong colourblind-safe palette, Arial TrueType):
  a  PDB-test-5k (4,830 in-tree; 726 canonical leave-out queries)
  b  AF-dom-test-8k (7,259 in-tree; 1,083 leave-out queries)
  c  AF-test-2k (1,733 in-tree; 437 leave-out queries)
  d  PDB-2025 ECOD X-group (1,610 in-tree; 365 leave-out; 12 aligners)
  e  SCOPe40 fold level (full 11,211-domain own trees: metafold unweighted, group-weighted G=92, & leave-out 689q)
  f  Swiss-Prot 546k cross-tree transfer using prebuilt afdb-swissprot.ict (99 queries, R1 other folds & R2 look-alikes)

Reads directly from verified research/tree_generality/stats_final/*.json.
Writes figures_v221/ed/supp8_tree_generality.{pdf,png,_preview.png} and ed/supp8_tree_generality_values.tsv.
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import nmstyle as S

R = Path(S.ROOT)
STATS = R / "research" / "tree_generality" / "stats_final"
OUT_ED = Path(S.OUT) / "ed"
OUT_ED.mkdir(parents=True, exist_ok=True)

# Wong colourblind-safe palette (matches ed_search.py & Fig. 3)
IC_EXH = "#2a78d6"
IC_DEF = "#15437c"
IC_FAST = "#5b9ee8"
LOL_COL = "#eb6834"
FS_COL = "#52514c"
FS_DEF = "#86847e"
RES_COL = "#009e73"
TM_COL = "#cc79a7"
KPAX_COL = "#762a83"
DALI_COL = "#c89614"
USA_COL = "#95938c"

ROWS = []


def load_sum(fn):
    return {r["arm"]: r for r in json.load(open(STATS / fn))}


def load_s40_sum():
    out = {}
    for sl in ("icarus", "tmalign", "lolalign", "dali_reseek", "foldseek"):
        for r in json.load(open(STATS / f"pq_scope40_{sl}_summary.json")):
            out[(r["arm"], r["regime"], r["rule"])] = r
    return out


s_h2 = load_sum("perquery_h2_summary.json")
s_h1d = load_sum("perquery_h1_domains_summary.json")
s_h1c = load_sum("perquery_h1_chains_summary.json")
s_pA = load_sum("perquery_partA_summary.json")
s_sp = load_sum("perquery_swissprot_summary.json")
s_s40 = load_s40_sum()

W, H = 180.0, 178.0
fig = S.figure(W, H)

# Top compact shared legend across full width (all 5 glyphs explicitly keyed)
ky = 3.2
S.f34_glyph(fig, 3.8, ky, W, H, marker="o", color=IC_EXH, filled=False, ms=3.0, mew=0.85)
S.note(fig, 6.2, ky - 1.15, "Pairwise", W, H, fontsize=5.0, color=S.INK2)
S.f34_line(fig, 21.0, 26.2, ky, W, H, color=IC_EXH, lw=1.05)
S.f34_glyph(fig, 26.7, ky, W, H, marker="o", color=IC_EXH, filled=True, ms=3.2, mew=0.35)
S.note(fig, 29.1, ky - 1.15, "+ Own tree (in-tree)", W, H, fontsize=5.0, fontweight="bold", color=S.INK)
S.f34_glyph(fig, 62.0, ky, W, H, marker="D", color=IC_EXH, filled=False, ms=2.8, mew=0.80)
S.note(fig, 64.4, ky - 1.15, "Leave-out (15–25% held out)", W, H, fontsize=5.0, color=S.INK2)
S.f34_glyph(fig, 102.5, ky, W, H, marker="s", color=IC_EXH, filled=False, ms=2.8, mew=0.80)
S.note(fig, 104.9, ky - 1.15, "SCOPe40 weighted (G = 92)", W, H, fontsize=5.0, color=S.INK2)
S.f34_glyph(fig, 145.5, ky, W, H, marker="^", color=IC_EXH, filled=False, ms=2.8, mew=0.80)
S.note(fig, 147.9, ky - 1.15, "Leave-out strict fold", W, H, fontsize=5.0, color=S.INK2)
S.f34_line(fig, 3.0, W - 3.0, 6.8, W, H, color=S.HAIR, lw=0.55)


def draw_dumbbell(ax, panel_id, bench_name, items, xlim, xticks, xlabel,
                  aux_marker="D", col_header=None, hide_yticks=False):
    """Draw paired horizontal arrow plot with aligned right-margin numeric column (zero marker ambiguity)."""
    n = len(items)
    if col_header:
        ax.text(1.03, -0.78, col_header, transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=4.35, color=S.MUTED, style="italic", clip_on=False)
    for i, (lbl, col, bold, bval, tval, aux, nt) in enumerate(items):
        # Arrow pairwise -> + tree
        if abs(tval - bval) >= 0.002:
            ax.annotate(
                "", xy=(tval, i), xytext=(bval, i),
                arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22", color=col,
                                lw=1.10 if bold else 0.85, shrinkA=1.8, shrinkB=1.4),
                zorder=3,
            )
        else:
            ax.plot([bval, tval], [i, i], color=col, lw=0.85, zorder=3)
        ax.plot([bval], [i], marker="o", ms=2.7, mfc="white", mec=col, mew=0.80, ls="none", zorder=4)
        ax.plot([tval], [i], marker="o", ms=3.0 if bold else 2.7, mfc=col, mec="white", mew=0.30, ls="none", zorder=5)
        if aux is not None:
            ax.plot([aux], [i], marker=aux_marker, ms=2.5, mfc="white", mec=col, mew=0.75, ls="none", zorder=6)
        val_txt = f"{tval:.3f} ({aux:.3f})" if aux is not None else f"{tval:.3f}"
        ax.text(1.03, i, val_txt, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=4.45,
                fontweight="bold" if bold else "normal", color=S.INK if bold else S.INK2, clip_on=False, zorder=6)
        ROWS.append((panel_id, bench_name, lbl, f"{bval:.6f}", f"{tval:.6f}", f"{tval - bval:+.6f}",
                     f"{aux:.6f}" if aux is not None else "", nt))

    ax.set_yticks(range(n))
    if hide_yticks:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
    else:
        ax.set_yticklabels([x[0] for x in items], fontsize=4.7)
        for tl, item in zip(ax.get_yticklabels(), items):
            if item[2]:
                tl.set_fontweight("bold")
                tl.set_color(S.INK)
            else:
                tl.set_color(S.INK2)
        ax.tick_params(axis="y", length=0, pad=1.8)
    ax.set_ylim(n - 0.45, -0.55)
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{x:.2f}" if (x * 10) % 1 else f"{x:.1f}" for x in xticks], fontsize=4.9)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=5.1, labelpad=1.8)


def panel_head(x, y, letter, title_txt, sub_txt):
    S.letter(fig, x, y, letter, W, H)
    S.note(fig, x + 4.0, y + 0.2, title_txt, W, H, fontsize=6.0, fontweight="bold")
    S.note(fig, x + 4.0, y + 3.6, sub_txt, W, H, fontsize=4.9, color=S.MUTED)


# ================================================================== Row 1: a (PDB-test-5k), b (AF-dom-test-8k), c (AF-test-2k)
Y1 = 8.6
panel_head(1.2, Y1, "a", "PDB-test-5k", "n = 4,830 in-tree; n = 726 leave-out")
items_a = [
    ("ICARUS2 (exh.)", IC_EXH, True, s_h2["ICARUS2 (exhaustive) [official .ict]"]["base_main"], s_h2["ICARUS2 (exhaustive) [official .ict]"]["tree_main"], s_h2["ICARUS2 (exhaustive) [official .ict]"]["tree_lo"], "official .ict"),
    ("ICARUS2 (def.)", IC_DEF, True, s_h2["ICARUS2 (default) [official .ict]"]["base_main"], s_h2["ICARUS2 (default) [official .ict]"]["tree_main"], s_h2["ICARUS2 (default) [official .ict]"]["tree_lo"], "official .ict"),
    ("LoL-align (2-st)", LOL_COL, False, s_h2["LoL-align (lolscore) [2-stage fam=0.65]"]["base_main"], s_h2["LoL-align (lolscore) [2-stage fam=0.65]"]["tree_main"], s_h2["LoL-align (lolscore) [2-stage fam=0.55]"]["tree_lo"], "2-stage fam=0.65 / LO fam=0.55"),
    ("LoL-align (prob)", LOL_COL, False, s_h2["LoL-align (logit prob) [2-stage fam=8]"]["base_main"], s_h2["LoL-align (logit prob) [2-stage fam=8]"]["tree_main"], s_h2["LoL-align (logit prob) [2-stage fam=8]"]["tree_lo"], "2-stage fam=8"),
    ("Foldseek exh (bits)", FS_COL, False, s_h2["Foldseek exh (bits) [2-stage fam=250]"]["base_main"], s_h2["Foldseek exh (bits) [2-stage fam=250]"]["tree_main"], s_h2["Foldseek exh (bits) [2-stage fam=250]"]["tree_lo"], "2-stage fam=250"),
    ("Foldseek exh (E)", FS_COL, False, s_h2["Foldseek exh (-log10 E) [1-stage]"]["base_main"], s_h2["Foldseek exh (-log10 E) [1-stage]"]["tree_main"], s_h2["Foldseek exh (-log10 E) [1-stage]"]["tree_lo"], "1-stage"),
    ("Foldseek def (bits)", FS_DEF, False, s_h2["Foldseek def (bits) [1-stage miss=0.0]"]["base_main"], s_h2["Foldseek def (bits) [1-stage miss=0.0]"]["tree_main"], s_h2["Foldseek def (bits) [1-stage miss=0.0]"]["tree_lo"], "1-stage miss=0"),
    ("Foldseek def (E)", FS_DEF, False, s_h2["Foldseek def (-log10 E) [1-stage miss=-1.0]"]["base_main"], s_h2["Foldseek def (-log10 E) [1-stage miss=-1.0]"]["tree_main"], s_h2["Foldseek def (-log10 E) [1-stage miss=-1.0]"]["tree_lo"], "1-stage miss=-1"),
    ("Reseek", RES_COL, False, s_h2["Reseek (-log10 P) [1-stage miss=0.0]"]["base_main"], s_h2["Reseek (-log10 P) [1-stage miss=0.0]"]["tree_main"], s_h2["Reseek (-log10 P) [1-stage miss=0.0]"]["tree_lo"], "1-stage miss=0"),
]
axa = S.axes_mm(fig, 21.8, Y1 + 8.6, 24.5, 41.4, W, H)
draw_dumbbell(axa, "a", "PDB-test-5k", items_a, (0.71, 0.95), [0.75, 0.85, 0.95], "Mean sensitivity (1st FP)",
              aux_marker="D", col_header="tree (LO)")

panel_head(61.5, Y1, "b", "AF-dom-test-8k", "n = 7,259 in-tree; n = 1,083 leave-out")
items_b = [
    ("ICARUS2 (exh.)", IC_EXH, True, s_h1d["ICARUS2 (exhaustive) [official .ict]"]["base_main"], s_h1d["ICARUS2 (exhaustive) [official .ict]"]["tree_main"], s_h1d["ICARUS2 (exhaustive) [official .ict]"]["tree_lo"], "official .ict"),
    ("ICARUS2 (def.)", IC_DEF, True, s_h1d["ICARUS2 (default) [official .ict]"]["base_main"], s_h1d["ICARUS2 (default) [official .ict]"]["tree_main"], s_h1d["ICARUS2 (default) [official .ict]"]["tree_lo"], "official .ict"),
    ("Foldseek exh (bits)", FS_COL, False, s_h1d["Foldseek exh (bits) [1-stage]"]["base_main"], s_h1d["Foldseek exh (bits) [1-stage]"]["tree_main"], s_h1d["Foldseek exh (bits) [1-stage]"]["tree_lo"], "1-stage"),
    ("LoL-align (lol)", LOL_COL, False, s_h1d["LoL-align (lolscore) [1-stage]"]["base_main"], s_h1d["LoL-align (lolscore) [1-stage]"]["tree_main"], s_h1d["LoL-align (lolscore) [1-stage]"]["tree_lo"], "1-stage"),
    ("Foldseek exh (E)", FS_COL, False, s_h1d["Foldseek exh (-log10 E) [1-stage]"]["base_main"], s_h1d["Foldseek exh (-log10 E) [1-stage]"]["tree_main"], s_h1d["Foldseek exh (-log10 E) [1-stage]"]["tree_lo"], "1-stage"),
    ("LoL-align (prob)", LOL_COL, False, s_h1d["LoL-align (logit prob) [1-stage]"]["base_main"], s_h1d["LoL-align (logit prob) [1-stage]"]["tree_main"], s_h1d["LoL-align (logit prob) [1-stage]"]["tree_lo"], "1-stage"),
    ("Foldseek def (bits)", FS_DEF, False, s_h1d["Foldseek def (bits) [1-stage miss=0.0]"]["base_main"], s_h1d["Foldseek def (bits) [1-stage miss=0.0]"]["tree_main"], s_h1d["Foldseek def (bits) [1-stage miss=0.0]"]["tree_lo"], "1-stage miss=0"),
    ("Foldseek def (E)", FS_DEF, False, s_h1d["Foldseek def (-log10 E) [1-stage miss=-1.0]"]["base_main"], s_h1d["Foldseek def (-log10 E) [1-stage miss=-1.0]"]["tree_main"], s_h1d["Foldseek def (-log10 E) [1-stage miss=-1.0]"]["tree_lo"], "1-stage miss=-1"),
    ("Reseek", RES_COL, False, s_h1d["Reseek (-log10 P) [1-stage miss=0.0]"]["base_main"], s_h1d["Reseek (-log10 P) [1-stage miss=0.0]"]["tree_main"], s_h1d["Reseek (-log10 P) [1-stage miss=0.0]"]["tree_lo"], "1-stage miss=0"),
]
axb = S.axes_mm(fig, 81.8, Y1 + 8.6, 24.5, 41.4, W, H)
draw_dumbbell(axb, "b", "AF-dom-test-8k", items_b, (0.69, 0.90), [0.7, 0.8, 0.9], "Mean sensitivity (1st FP)",
              aux_marker="D", col_header="tree (LO)")

panel_head(121.5, Y1, "c", "AF-test-2k (full chains)", "n = 1,733 in-tree; n = 437 leave-out")
items_c = [
    ("LoL-align (prob)", LOL_COL, False, s_h1c["LoL-align (logit prob) [1-stage]"]["base_main"], s_h1c["LoL-align (logit prob) [1-stage]"]["tree_main"], s_h1c["LoL-align (logit prob) [1-stage]"]["tree_lo"], "1-stage"),
    ("LoL-align (lol)", LOL_COL, False, s_h1c["LoL-align (lolscore) [1-stage]"]["base_main"], s_h1c["LoL-align (lolscore) [1-stage]"]["tree_main"], s_h1c["LoL-align (lolscore) [1-stage]"]["tree_lo"], "1-stage"),
    ("Foldseek exh (bits)", FS_COL, False, s_h1c["Foldseek exh (bits) [1-stage]"]["base_main"], s_h1c["Foldseek exh (bits) [1-stage]"]["tree_main"], s_h1c["Foldseek exh (bits) [1-stage]"]["tree_lo"], "1-stage"),
    ("ICARUS2 (exh.)", IC_EXH, True, s_h1c["ICARUS2 (exhaustive) [official .ict]"]["base_main"], s_h1c["ICARUS2 (exhaustive) [official .ict]"]["tree_main"], s_h1c["ICARUS2 (exhaustive) [official .ict]"]["tree_lo"], "official .ict"),
    ("ICARUS2 (def.)", IC_DEF, True, s_h1c["ICARUS2 (default) [official .ict]"]["base_main"], s_h1c["ICARUS2 (default) [official .ict]"]["tree_main"], s_h1c["ICARUS2 (default) [official .ict]"]["tree_lo"], "official .ict"),
    ("Foldseek def (bits)", FS_DEF, False, s_h1c["Foldseek def (bits) [1-stage miss=0.0]"]["base_main"], s_h1c["Foldseek def (bits) [1-stage miss=0.0]"]["tree_main"], s_h1c["Foldseek def (bits) [1-stage miss=0.0]"]["tree_lo"], "1-stage miss=0"),
    ("Foldseek exh (E)", FS_COL, False, s_h1c["Foldseek exh (-log10 E) [1-stage]"]["base_main"], s_h1c["Foldseek exh (-log10 E) [1-stage]"]["tree_main"], s_h1c["Foldseek exh (-log10 E) [1-stage]"]["tree_lo"], "1-stage"),
    ("Foldseek def (E)", FS_DEF, False, s_h1c["Foldseek def (-log10 E) [1-stage miss=-1.0]"]["base_main"], s_h1c["Foldseek def (-log10 E) [1-stage miss=-1.0]"]["tree_main"], s_h1c["Foldseek def (-log10 E) [1-stage miss=-1.0]"]["tree_lo"], "1-stage miss=-1"),
    ("Reseek", RES_COL, False, s_h1c["Reseek (-log10 P) [1-stage miss=0.0]"]["base_main"], s_h1c["Reseek (-log10 P) [1-stage miss=0.0]"]["tree_main"], s_h1c["Reseek (-log10 P) [1-stage miss=0.0]"]["tree_lo"], "1-stage miss=0"),
]
axc = S.axes_mm(fig, 141.8, Y1 + 8.6, 24.5, 41.4, W, H)
draw_dumbbell(axc, "c", "AF-test-2k", items_c, (0.74, 0.87), [0.75, 0.80, 0.85], "Mean sensitivity (1st FP)",
              aux_marker="D", col_header="tree (LO)")


# ================================================================== Row 2: d (PDB-2025, 12 tools) & e (SCOPe40 11k-node trees)
Y2 = 64.0
panel_head(1.2, Y2, "d", "PDB-2025 (ECOD X-group)", "n = 1,610 in-tree; n = 365 leave-out (12 aligners)")
items_d = [
    ("ICARUS2", IC_EXH, True, s_pA["ICARUS2 [official db.ict]"]["base_head"], s_pA["ICARUS2 [official db.ict]"]["tree_head"], s_pA["ICARUS2 [official db.ict]"]["tree_lo_head"], "v2.21.0 official db.ict / 2-st LO"),
    ("KPAX", KPAX_COL, False, s_pA["KPAX (G-score) [1-stage miss=0.0]"]["base_head"], s_pA["KPAX (G-score) [1-stage miss=0.0]"]["tree_head"], s_pA["KPAX (G-score) [1-stage miss=0.0]"]["tree_lo_head"], "1-stage miss=0"),
    ("LoL-align (lol)", LOL_COL, False, s_pA["LoL-align (lolscore) [1-stage]"]["base_head"], s_pA["LoL-align (lolscore) [1-stage]"]["tree_head"], s_pA["LoL-align (lolscore) [1-stage]"]["tree_lo_head"], "1-stage"),
    ("LoL-align (prob)", LOL_COL, False, s_pA["LoL-align (logit prob) [1-stage]"]["base_head"], s_pA["LoL-align (logit prob) [1-stage]"]["tree_head"], s_pA["LoL-align (logit prob) [1-stage]"]["tree_lo_head"], "1-stage"),
    ("DALI", DALI_COL, False, s_pA["DALI (Z-score) [1-stage miss=0.0]"]["base_head"], s_pA["DALI (Z-score) [1-stage miss=0.0]"]["tree_head"], s_pA["DALI (Z-score) [1-stage miss=0.0]"]["tree_lo_head"], "1-stage miss=0"),
    ("Foldseek exh (bits)", FS_COL, False, s_pA["Foldseek exh (bits) [1-stage]"]["base_head"], s_pA["Foldseek exh (bits) [1-stage]"]["tree_head"], s_pA["Foldseek exh (bits) [1-stage]"]["tree_lo_head"], "1-stage"),
    ("TM-align", TM_COL, False, s_pA["TM-align (min TM) [1-stage]"]["base_head"], s_pA["TM-align (min TM) [1-stage]"]["tree_head"], s_pA["TM-align (min TM) [1-stage]"]["tree_lo_head"], "1-stage"),
    ("Foldseek def (bits)", FS_DEF, False, s_pA["Foldseek def (bits) [1-stage miss=0.0]"]["base_head"], s_pA["Foldseek def (bits) [1-stage miss=0.0]"]["tree_head"], s_pA["Foldseek def (bits) [1-stage miss=0.0]"]["tree_lo_head"], "1-stage miss=0"),
    ("Foldseek exh (E)", FS_COL, False, s_pA["Foldseek exh (-log10 E) [1-stage]"]["base_head"], s_pA["Foldseek exh (-log10 E) [1-stage]"]["tree_head"], s_pA["Foldseek exh (-log10 E) [1-stage]"]["tree_lo_head"], "1-stage"),
    ("Foldseek def (E)", FS_DEF, False, s_pA["Foldseek def (-log10 E) [1-stage miss=-1.0]"]["base_head"], s_pA["Foldseek def (-log10 E) [1-stage miss=-1.0]"]["tree_head"], s_pA["Foldseek def (-log10 E) [1-stage miss=-1.0]"]["tree_lo_head"], "1-stage miss=-1"),
    ("Reseek", RES_COL, False, s_pA["Reseek (-log10 P) [1-stage miss=0.0]"]["base_head"], s_pA["Reseek (-log10 P) [1-stage miss=0.0]"]["tree_head"], s_pA["Reseek (-log10 P) [1-stage miss=0.0]"]["tree_lo_head"], "1-stage miss=0"),
    ("US-align -mm 7", USA_COL, False, s_pA["US-align -mm 7 (min TM) [1-stage]"]["base_head"], s_pA["US-align -mm 7 (min TM) [1-stage]"]["tree_head"], s_pA["US-align -mm 7 (min TM) [1-stage]"]["tree_lo_head"], "1-stage mirrored"),
]
axd = S.axes_mm(fig, 23.0, Y2 + 8.8, 46.5, 48.2, W, H)
draw_dumbbell(axd, "d", "PDB-2025 (ECOD X)", items_d, (0.18, 0.56), [0.2, 0.3, 0.4, 0.5],
              "Mean sensitivity up to first FP (ECOD X)", aux_marker="D", col_header="tree (LO)")

panel_head(86.5, Y2, "e", "SCOPe40 fold sensitivity (11,211-domain trees)", "Left: metafold rule (sq. weighted G = 92); Right: leave-out (n = 689; tri. strict)")
s40_list = [
    ("ICARUS2 (exh.)", IC_EXH, True, "ICARUS2 exh [pairwise]", "ICARUS2 exh [official tree]"),
    ("ICARUS2 (def.)", IC_DEF, True, "ICARUS2 def [pairwise]", "ICARUS2 def [official tree]"),
    ("TM-align", TM_COL, False, "TM-align (TM-score) [pairwise]", "TM-align (TM-score) [1-stage]"),
    ("LoL-align (lol 2-st)", LOL_COL, False, "LoL-align (lolscore) [pairwise]", "LoL-align (lolscore) [2-stage fam=0.55]"),
    ("LoL-align (prob 1-st)", LOL_COL, False, "LoL-align (logit prob) [pairwise]", "LoL-align (logit prob) [1-stage]"),
    ("LoL-align (prob 2-st)", LOL_COL, False, "LoL-align (logit prob) [pairwise]", "LoL-align (logit prob) [2-stage fam=8.0]"),
    ("DALI", DALI_COL, False, "DALI (Z-score) [pairwise]", "DALI (Z-score) [1-stage miss=0.0]"),
    ("Foldseek exh (bits)", FS_COL, False, "Foldseek exh (bits) [pairwise]", "Foldseek exh (bits) [1-stage miss=0.0]"),
    ("Foldseek exh (E)", FS_COL, False, "Foldseek exh (-log10 E) [pairwise]", "Foldseek exh (-log10 E) [1-stage]"),
    ("Foldseek def (bits)", FS_DEF, False, "Foldseek def (bits) [pairwise]", "Foldseek def (bits) [1-stage miss=0.0]"),
    ("Foldseek def (E)", FS_DEF, False, "Foldseek def (-log10 E) [pairwise]", "Foldseek def (-log10 E) [1-stage miss=-1.0]"),
    ("Reseek 3.01*", RES_COL, False, "Reseek 3.01 (-log10 P) [pairwise]", "Reseek 3.01 (-log10 P) [1-stage min_obs]"),
]

items_e1 = [
    (lbl, col, bold,
     s_s40[(kb, "full_3566", "meta")]["fold"],
     s_s40[(kt, "full_placed", "meta")]["fold"],
     s_s40[(kt, "full_placed", "meta")]["w_fold"],
     "in-tree full_placed + wFo")
    for lbl, col, bold, kb, kt in s40_list
]
items_e2 = [
    (lbl, col, bold,
     s_s40[(kb, "leaveout_689", "meta")]["fold"],
     s_s40[(kt, "leaveout_689", "meta")]["fold"],
     s_s40[(kt, "leaveout_689", "strict")]["fold"],
     "LO meta (aux=LO strict fold)")
    for lbl, col, bold, kb, kt in s40_list
]

axe1 = S.axes_mm(fig, 110.5, Y2 + 8.8, 22.0, 48.2, W, H)
draw_dumbbell(axe1, "e1", "SCOPe40 fold (in-tree)", items_e1, (0.08, 0.52), [0.1, 0.3, 0.5],
              "In-tree fold (sq. weighted)", aux_marker="s", col_header="tree (wt)")

axe2 = S.axes_mm(fig, 146.5, Y2 + 8.8, 20.5, 48.2, W, H)
draw_dumbbell(axe2, "e2", "SCOPe40 fold (leave-out 689q)", items_e2, (0.08, 0.52), [0.1, 0.3, 0.5],
              "Leave-out fold (tri. strict)", aux_marker="^", col_header="LO (str)", hide_yticks=True)


# ================================================================== Row 3: f (Swiss-Prot 546k cross-tree transfer)
Y3 = 126.8
panel_head(1.2, Y3, "f", "Swiss-Prot 546k cross-tree transfer (prebuilt afdb-swissprot.ict, n = 99 queries)",
           "Pairwise 3D index drives the 546k gain; shared 546k tree lifts every aligner modestly (left: other folds R1; right: analogs as FP R2)")

sp_lol_key = next(k for k in s_sp if k.startswith("LoL-align") and "lolscore" in k)
sp_prob_key = next(k for k in s_sp if k.startswith("LoL-align") and "logit prob" in k)
sp_order = [
    ("ICARUS2 (exh.)", IC_EXH, True, "ICARUS2 (exhaustive)"),
    ("ICARUS2 (def.)", IC_DEF, True, "ICARUS2 (default)"),
    ("ICARUS2 --fast", IC_FAST, True, "ICARUS2 --fast"),
    ("LoL-align (lol)", LOL_COL, False, sp_lol_key),
    ("LoL-align (prob)", LOL_COL, False, sp_prob_key),
    ("Foldseek (bits)", FS_COL, False, "Foldseek (bits)"),
    ("Foldseek (-log10 E)", FS_DEF, False, "Foldseek (-log10 E)"),
    ("Reseek", RES_COL, False, "Reseek (-log10 P)"),
]
items_f1 = [(lbl, col, bold, s_sp[k]["base_r1"], s_sp[k]["tree_r1"], None, "Swiss-Prot R1 other folds") for lbl, col, bold, k in sp_order]
items_f2 = [(lbl, col, bold, s_sp[k]["base_r2"], s_sp[k]["tree_r2"], None, "Swiss-Prot R2 look-alikes") for lbl, col, bold, k in sp_order]

axf1 = S.axes_mm(fig, 25.0, Y3 + 8.8, 56.0, 30.2, W, H)
draw_dumbbell(axf1, "f1", "Swiss-Prot 546k (other folds R1)", items_f1, (0.50, 0.80), [0.5, 0.6, 0.7, 0.8],
              "Mean sensitivity up to first FP (other folds)", col_header="+tree")

axf2 = S.axes_mm(fig, 113.0, Y3 + 8.8, 56.0, 30.2, W, H)
draw_dumbbell(axf2, "f2", "Swiss-Prot 546k (analogs = FP R2)", items_f2, (0.50, 0.80), [0.5, 0.6, 0.7, 0.8],
              "Mean sensitivity up to first FP (analogs = FP)", col_header="+tree")

S.note(fig, 3.0, 173.0,
       "All own trees built with the exact UPGMA algorithm (icarus cluster --from-scores / icarus rerank). Right columns show in-tree (leave-out / weighted / strict) means.\n"
       "* Reseek SCOPe40 tree built from the 3,566-query graph. In f, competitor scores are quantile-calibrated onto the prebuilt 546,223-model tree before Tree::place.",
       W, H, fontsize=4.8, color=S.MUTED, linespacing=1.18)

fig.savefig(OUT_ED / "supp8_tree_generality.pdf", facecolor="white")
fig.savefig(OUT_ED / "supp8_tree_generality.png", dpi=600, facecolor="white")
fig.savefig(OUT_ED / "supp8_tree_generality_preview.png", dpi=200, facecolor="white")
plt.close(fig)

tsv_p = OUT_ED / "supp8_tree_generality_values.tsv"
with open(tsv_p, "w") as f:
    f.write("panel\tbenchmark\tmethod\tpairwise_mean\ttree_mean\tlift_abs\taux_metric\tnote\n")
    for r in ROWS:
        f.write("\t".join(str(x) for x in r) + "\n")
print(f"Saved ed/supp8_tree_generality.{{pdf,png,_preview.png}} & {tsv_p.name} ({len(ROWS)} rows)")
