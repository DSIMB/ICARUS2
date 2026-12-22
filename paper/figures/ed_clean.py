#!/usr/bin/env python3
"""Extended Data Figs. 4 and 5 (NRJ final artwork specification) for ICARUS2 (v2.21.0):
  - ED Fig. 4 (ed/ed4_h2.{png,pdf,_preview.png}): PDB-test-5k (5,544 independent PDB domains)
      a  Sorted per-query sensitivity up to 1st FP (n = 4,830, clean full-frame curves)
      b  Precision-recall (macro-averaged, n = 4,830, clean full-frame curves)
      c  All 4,830 queries: mean sensitivity (1st FP, 95% query CI) & AUPRC side-by-side
      d  300-query subset adding slower aligners (n = 261, 95% query CI)
  - ED Fig. 5 (ed/ed5_h1_swissprot.{png,pdf,_preview.png}): AF-dom-test-8k, AF-test-2k, Swiss-Prot (546k)
      a-c  Mean sensitivity up to 1st FP (95% query CI; domains vs full chains clearly marked)
      d-f  Precision-recall (macro-averaged) curves with ranked AUPRC keys

Sources (100% primary v2.21.0 data; zero resampling drift):
  - data/v221_bench/eval_dropin/{h2,h1_domains,h1_chains,swissprot}.json & *_perquery.npz
  - report/figures/values_clean_v221.tsv (exact locked 95% query bootstrap CIs)

Writes:
  - figures_v221/ed/ed4_h2.{png,pdf,_preview.png}
  - figures_v221/ed/ed5_h1_swissprot.{png,pdf,_preview.png}
  - figures_v221/ed/ed4-5_values_as_drawn.tsv
"""
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import nmstyle as S

R = Path(S.ROOT)
EVAL = R / "data" / "v221_bench" / "eval_dropin"
P_CLEAN = R / "report" / "figures" / "values_clean_v221.tsv"
OUT_ED = Path(S.OUT) / "ed"
OUT_ED.mkdir(parents=True, exist_ok=True)

# Colourblind-safe palette (Wong 2011 / NRJ compliant, paired with distinct linestyles & markers)
TEAL = "#0b8a8f"
BLUE = "#2a78d6"
BLUE_D = "#15437c"
BLUE_L = "#5b9ee8"
RED = "#d9483b"
ORANGE = "#eb6834"
AQUA = "#009e73"     # Wong 2011 bluish-green (strong blue separation from RED/ORANGE under deuteranopia)
AMBER = "#d99300"
MAGENTA = "#cc79a7"
VIOLET = "#6250d6"

# (color, linestyle, marker, display_name, short_name)
STYLE = {
    "ICARUS + tree":           (TEAL,     "-",                     "o", "ICARUS2 (sensitive)",     "ICARUS2 (sens.)"),
    "ICARUS":                  (BLUE,     "-",                     "o", "ICARUS2 --exhaustive",    "ICARUS2 (exh.)"),
    "ICARUS --sensitive":      (BLUE_D,   (0, (1.4, 1.3)),         "s", "ICARUS2 (default)",       "ICARUS2 (def.)"),
    "ICARUS --prefilter":      (BLUE_L,   (0, (4.5, 1.3, 1, 1.3)), "v", "ICARUS2 --fast",          "ICARUS2 --fast"),
    "ICARUS (E-value)":        ("#3b6496",(0, (3.0, 1.5)),         "p", "ICARUS2 (E-value)",       "ICARUS2 (E-val)"),
    "LoL-align":               (RED,      "-",                     "*", "LoL-align",               "LoL-align"),
    "LoL-align (probability)": (RED,      (0, (3.0, 1.5)),         "v", "LoL-align (probability)", "LoL-align (prob.)"),
    "Foldseek":                (ORANGE,   "-",                     "D", "Foldseek",                "Foldseek"),
    "Foldseek, every pair":    (ORANGE,   (0, (3.0, 1.5)),         "d", "Foldseek (exhaustive)",   "Foldseek (exh.)"),
    "Reseek":                  (AQUA,     "-",                     "h", "Reseek",                  "Reseek"),
    "DALI":                    (AMBER,    "-",                     "o", "DALI",                    "DALI"),
    "KPAX":                    (VIOLET,   (0, (3.0, 1.5)),         "P", "KPAX",                    "KPAX"),
    "TM-align":                (MAGENTA,  "-",                     "^", "TM-align",                "TM-align"),
    "US-align -mm 7":          (MAGENTA,  (0, (3.0, 1.5)),         ">", "US-align -mm 7",          "US-align -mm 7"),
    "KPAX flexible":           (VIOLET,   "-",                     "P", "KPAX flexible",           "KPAX flexible"),
}

DRAW_ORDER = [
    "Foldseek", "Foldseek, every pair", "Reseek",
    "LoL-align (probability)", "LoL-align",
    "ICARUS (E-value)", "ICARUS --prefilter", "ICARUS --sensitive", "ICARUS",
]
SLOWER_SET = {"DALI", "KPAX", "TM-align", "US-align -mm 7", "KPAX flexible"}

# Load locked 95% query bootstrap intervals (zero resampling drift)
CI_LOOK = {}
with open(P_CLEAN) as f:
    for r in csv.DictReader(f, delimiter="\t"):
        if r["measure"] == "mean sensitivity" and r["low"]:
            CI_LOOK[(r["set"], r["program"])] = (float(r["value"]), float(r["low"]), float(r["high"]))


def get_ci(set_key, prog, mean_check=None):
    v, lo, hi = CI_LOOK[(set_key, prog)]
    if mean_check is not None:
        assert abs(v - mean_check) < 1e-6, f"CI mismatch for {set_key}/{prog}: {v} vs {mean_check}"
    return v, lo, hi


def is_icarus(p):
    return p.startswith("ICARUS")


def shown(p):
    return STYLE[p][3]


def short(p):
    return STYLE[p][4]


def draw_curve(ax, x, y, prog, lw=1.05, markevery=0.14, ms=2.6, zorder_base=2):
    col, ls, mk, _, _ = STYLE[prog]
    zo = zorder_base + (3 if prog == "ICARUS + tree" else (2 if is_icarus(prog) else 0))
    lw_use = lw + (0.28 if prog == "ICARUS + tree" else (0.12 if prog == "ICARUS" else 0.0))
    ms_use = ms + (0.8 if mk == "*" else 0.0)
    ax.plot(x, y, color=col, ls=ls, lw=lw_use, marker=mk, ms=ms_use, markevery=markevery,
            mec="white", mew=0.30, zorder=zo, clip_on=True)


def draw_top_legend(fig, progs, W, H, y_top, ncol=5, row_h=3.6):
    """Draw a clean multi-column shared method legend across the top of the figure (neutral dark ink text)."""
    x_left, x_right = 6.0, W - 4.0
    col_w = (x_right - x_left) / ncol
    for idx, p in enumerate(progs):
        r = idx // ncol
        c = idx % ncol
        col, ls, mk, name, _ = STYLE[p]
        x0 = x_left + c * col_w
        y0 = y_top + r * row_h + 1.2
        fx0, fy = S.f34_xy(x0, y0, W, H)
        fx1, _ = S.f34_xy(x0 + 6.2, y0, W, H)
        fm, _ = S.f34_xy(x0 + 3.1, y0, W, H)
        fig.add_artist(Line2D([fx0, fx1], [fy, fy], color=col, ls=ls, lw=1.15,
                              transform=fig.transFigure))
        fig.add_artist(Line2D([fm], [fy], color=col, marker=mk, ms=3.4 if mk != "*" else 4.5,
                              mec="white", mew=0.35, ls="none", transform=fig.transFigure))
        S.note(fig, x0 + 7.2, y0 - 1.15, name, W, H, fontsize=5.15,
               fontweight="bold" if is_icarus(p) else "normal",
               color=S.INK if is_icarus(p) else S.INK2)


def save_ed(fig, stem):
    fig.savefig(OUT_ED / f"{stem}.pdf", dpi=600)
    fig.savefig(OUT_ED / f"{stem}.png", dpi=600)
    fig.savefig(OUT_ED / f"{stem}_preview.png", dpi=200)


ROWS = []


# ==============================================================================
# EXTENDED DATA FIG. 4: PDB-test-5k (5,544 independent PDB domains)
# ==============================================================================
def build_ed4():
    d = json.loads((EVAL / "h2.json").read_text())
    z = np.load(EVAL / "h2_perquery.npz")
    main = d["readings"]["main"]
    allq = {k: v for k, v in main["all queries"].items() if isinstance(v, dict) and "mean" in v and "graph" not in k and "tree" not in k}
    sub = {k: v for k, v in main["300 queries"].items() if isinstance(v, dict) and "mean" in v and "graph" not in k and "tree" not in k}

    W, H = 180.0, 156.5
    fig = S.figure(W, H)

    # Top legend (14 strictly pairwise methods in 3 clean rows x 5 columns)
    leg_progs = [
        "ICARUS", "ICARUS --sensitive", "ICARUS --prefilter", "ICARUS (E-value)",
        "LoL-align", "LoL-align (probability)", "Foldseek", "Foldseek, every pair", "Reseek",
        "DALI", "KPAX", "TM-align", "US-align -mm 7", "KPAX flexible",
    ]
    draw_top_legend(fig, leg_progs, W, H, y_top=2.0, ncol=5, row_h=3.8)
    S.f34_line(fig, 3.0, W - 3.0, 14.3, W, H, color=S.HAIR, lw=0.55)

    # ------------------------------------------------------------------ Panel a: Sensitivity up to 1st FP
    S.letter(fig, 1.5, 16.5, "a", W, H)
    S.note(fig, 5.8, 16.8, "PDB-test-5k sensitivity up to 1st FP (n = 4,830 domains)", W, H,
           fontsize=6.2, fontweight="bold")
    axa = S.axes_mm(fig, 12.5, 22.8, 72.5, 51.5, W, H)

    curves_a = {}
    for p in DRAW_ORDER:
        if p in allq and f"main|all|{p}" in z:
            v = np.sort(np.asarray(z[f"main|all|{p}"], float))[::-1]
            curves_a[p] = (np.arange(len(v)) / max(1, len(v) - 1), v)

    for p in DRAW_ORDER:
        if p in curves_a:
            x, y = curves_a[p]
            draw_curve(axa, x, y, p, lw=1.0, markevery=0.14, ms=2.5)

    axa.set_xlim(0, 1.0)
    axa.set_ylim(-0.02, 1.02)
    axa.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axa.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axa.set_xlabel("Fraction of queries")
    axa.set_ylabel("Sensitivity up to 1st FP")

    # ------------------------------------------------------------------ Panel b: Precision-recall (macro-averaged)
    S.letter(fig, 93.0, 16.5, "b", W, H)
    S.note(fig, 97.3, 16.8, "Precision–recall (macro-averaged, n = 4,830)", W, H,
           fontsize=6.2, fontweight="bold")
    axb = S.axes_mm(fig, 103.5, 22.8, 72.5, 51.5, W, H)

    for p in DRAW_ORDER:
        if p == "LoL-align" or p not in allq:
            continue
        c = np.asarray(allq[p]["pr_curve"], float)
        if len(c):
            draw_curve(axb, c[:, 1], c[:, 0], p, lw=1.0, markevery=0.14, ms=2.5)

    axb.set_xlim(0, 1.0)
    axb.set_ylim(-0.02, 1.02)
    axb.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axb.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axb.set_xlabel("Recall (macro-averaged across queries)")
    axb.set_ylabel("Precision")

    # ------------------------------------------------------------------ Panel c: All 4,830 queries — Sens & AUPRC
    S.letter(fig, 1.5, 83.0, "c", W, H)
    S.note(fig, 5.8, 83.3, "Mean sensitivity and AUPRC (n = 4,830)", W, H, fontsize=6.2, fontweight="bold")

    c_rows = []
    for p, v in allq.items():
        m, lo, hi = get_ci("h2 all queries", p, mean_check=float(np.asarray(z[f"main|all|{p}"], float).mean()))
        auprc = float(v["pr_auc"])
        c_rows.append((p, m, lo, hi, auprc, v["found_at"]))
        ROWS.append(("ED4c", "PDB-test-5k (n=4,830)", "mean sensitivity (1st FP)", shown(p),
                     f"{m:.4f}", f"{lo:.4f}", f"{hi:.4f}", f"AUPRC={auprc:.4f}"))
        ROWS.append(("ED4c", "PDB-test-5k (n=4,830)", "AUPRC (macro-averaged)", shown(p),
                     f"{auprc:.4f}", "", "", ";".join(f"R@{k}={x:.4f}" for k, x in v["found_at"].items())))
    c_rows.sort(key=lambda r: -r[1])

    axc1 = S.axes_mm(fig, 33.5, 92.2, 23.0, 48.0, W, H)
    axc2 = S.axes_mm(fig, 65.5, 92.2, 23.0, 48.0, W, H)

    ys = np.arange(len(c_rows))
    for i, (p, m, lo, hi, auprc, _) in enumerate(c_rows):
        col = STYLE[p][0]
        ic = is_icarus(p)
        axc1.barh(i, m, height=0.64, color=col, alpha=0.92 if ic else 0.75, edgecolor="none", zorder=3)
        axc1.plot([lo, hi], [i, i], color=S.INK, lw=0.8, zorder=4, solid_capstyle="butt")
        axc1.text(1.03, i, f"{m:.3f}", ha="left", va="center", fontsize=5.0,
                  fontweight="bold" if ic else "normal", color=S.INK if ic else S.INK2)

        is_raw_lol = (p == "LoL-align")
        axc2.barh(i, auprc, height=0.64,
                  color="white" if is_raw_lol else col,
                  alpha=1.0 if is_raw_lol else (0.82 if ic else 0.65),
                  edgecolor=col if is_raw_lol else "none",
                  lw=0.85 if is_raw_lol else 0.0, zorder=3)
        axc2.text(1.03, i, f"{auprc:.3f}{'*' if is_raw_lol else ''}", ha="left", va="center", fontsize=5.0,
                  fontweight="bold" if ic else "normal", color=S.INK if ic else S.INK2)

    axc1.set_yticks(ys)
    axc1.set_yticklabels([shown(r[0]) for r in c_rows], fontsize=5.15)
    for tl, r in zip(axc1.get_yticklabels(), c_rows):
        if is_icarus(r[0]):
            tl.set_fontweight("bold")
            tl.set_color(S.INK)
        else:
            tl.set_color(S.INK2)
    axc1.tick_params(axis="y", length=0, pad=2.5)
    axc2.set_yticks(ys)
    axc2.set_yticklabels([])
    axc2.tick_params(axis="y", length=0)
    for ax_sub, ttl in ((axc1, "Mean sens. (1st FP)"), (axc2, "AUPRC (macro-avg)")):
        ax_sub.set_ylim(len(c_rows) - 0.45, -0.55)
        ax_sub.set_xlim(0, 1.0)
        ax_sub.set_xticks([0, 0.5, 1.0])
        ax_sub.set_xticklabels(["0.0", "0.5", "1.0"], fontsize=5.0)
        ax_sub.set_title(ttl, fontsize=5.25, fontweight="bold", color=S.INK, pad=3.0)
        ax_sub.spines["left"].set_color(S.INK2)
        ax_sub.spines["left"].set_linewidth(0.5)

    # ------------------------------------------------------------------ Panel d: 300-query subset (n = 261)
    S.letter(fig, 97.5, 83.0, "d", W, H)
    S.note(fig, 101.8, 83.3, "300-query subset with slower aligners (n = 261)", W, H, fontsize=6.2, fontweight="bold")

    d_rows = []
    for p in sub:
        m, lo, hi = get_ci("h2 300 queries", p, mean_check=float(np.asarray(z[f"main|300|{p}"], float).mean()))
        d_rows.append((p, m, lo, hi))
        ROWS.append(("ED4d", "PDB-test-5k 300q (n=261)", "mean sensitivity (1st FP)", shown(p),
                     f"{m:.4f}", f"{lo:.4f}", f"{hi:.4f}", "slower_aligner" if p in SLOWER_SET else ""))
    d_rows.sort(key=lambda r: -r[1])

    axd = S.axes_mm(fig, 130.5, 89.2, 38.5, 51.0, W, H)

    ysd = np.arange(len(d_rows))
    for i, (p, m, lo, hi) in enumerate(d_rows):
        col = STYLE[p][0]
        ic = is_icarus(p)
        axd.barh(i, m, height=0.66, color=col, alpha=0.92 if ic else 0.75, edgecolor="none", zorder=3)
        axd.plot([lo, hi], [i, i], color=S.INK, lw=0.75, zorder=4, solid_capstyle="butt")
        axd.text(1.025, i, f"{m:.3f}", ha="left", va="center", fontsize=5.0,
                 fontweight="bold" if ic else "normal", color=S.INK if ic else S.INK2)

    axd.set_yticks(ysd)
    axd.set_yticklabels([shown(r[0]) + ("†" if r[0] in SLOWER_SET else "") for r in d_rows], fontsize=5.0)
    for tl, r in zip(axd.get_yticklabels(), d_rows):
        if is_icarus(r[0]):
            tl.set_fontweight("bold")
            tl.set_color(S.INK)
        else:
            tl.set_color(S.INK2)
    axd.tick_params(axis="y", length=0, pad=2.5)
    axd.set_ylim(len(d_rows) - 0.45, -0.55)
    axd.set_xlim(0, 1.0)
    axd.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axd.set_xticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=5.0)
    axd.set_xlabel("Mean sensitivity up to 1st FP")
    axd.spines["left"].set_color(S.INK2)
    axd.spines["left"].set_linewidth(0.5)

    S.note(fig, 5.5, 148.0,
           "* Raw LoL-score is unnormalized across queries (open bar in c; omitted from PR curve in b; see LoL-align probability).\n"
           "† Slower aligners evaluated on the 300-query subset only.  Error bars show 95% query bootstrap CIs.",
           W, H, fontsize=5.0, color=S.INK2, linespacing=1.22)

    save_ed(fig, "ed4_h2")
    print("Saved ed/ed4_h2.{png,pdf,_preview.png}")


# ==============================================================================
# EXTENDED DATA FIG. 5: AF-dom-test-8k, AF-test-2k, Swiss-Prot (546k models)
# ==============================================================================
def build_ed5():
    d_dom = json.loads((EVAL / "h1_domains.json").read_text())
    d_chn = json.loads((EVAL / "h1_chains.json").read_text())
    d_sp = json.loads((EVAL / "swissprot.json").read_text())
    z_dom = np.load(EVAL / "h1_domains_perquery.npz")
    z_chn = np.load(EVAL / "h1_chains_perquery.npz")

    dom_all = {k: v for k, v in d_dom["readings"]["main"]["all queries"].items()
               if isinstance(v, dict) and "mean" in v and "graph" not in k and "tree" not in k}
    chn_all = {k: v for k, v in d_chn["readings"]["main"]["all queries"].items()
               if isinstance(v, dict) and "mean" in v and "graph" not in k and "tree" not in k}
    # Swiss-Prot: strictly pairwise methods (matching a and b)
    sp_ana = {k: v for k, v in d_sp["readings"]["look-alikes"].items() if "tree" not in k and "graph" not in k}
    sp_oth = {k: v for k, v in d_sp["readings"]["other folds"].items() if "tree" not in k and "graph" not in k}

    W, H = 180.0, 146.5
    fig = S.figure(W, H)

    # Top shared legend (9 strictly pairwise methods in 2 clean rows x 5 columns)
    leg_progs = [
        "ICARUS", "ICARUS --sensitive", "ICARUS --prefilter", "ICARUS (E-value)",
        "LoL-align", "LoL-align (probability)", "Foldseek", "Foldseek, every pair", "Reseek",
    ]
    draw_top_legend(fig, leg_progs, W, H, y_top=2.0, ncol=5, row_h=3.8)
    S.f34_line(fig, 3.0, W - 3.0, 10.6, W, H, color=S.HAIR, lw=0.55)

    # ------------------------------------------------------------------ Top row (a, b, c): Mean sensitivity (1st FP)
    top_specs = [
        ("a", 1.5, 25.8, 24.0, "AF-dom-test-8k", "8,000 AlphaFold domains (n = 7,259)", "h1_domains", dom_all, z_dom, None),
        ("b", 61.5, 85.8, 24.0, "AF-test-2k", "2,000 AlphaFold full chains (n = 1,733)", "h1_chains", chn_all, z_chn, None),
        ("c", 121.5, 143.5, 19.2, "Swiss-Prot (546k models)", "99 queries (49 domains, 50 chains)", "swissprot", sp_ana, None, sp_oth),
    ]

    for letter, lx, ax_x, ax_w, title, sub_t, set_key, res_dict, z_npz, other_dict in top_specs:
        S.letter(fig, lx, 12.6, letter, W, H)
        S.note(fig, lx + 4.0, 12.8, title, W, H, fontsize=6.0, fontweight="bold")
        S.note(fig, lx + 4.0, 16.4, sub_t, W, H, fontsize=5.0, color=S.INK2)

        rows = []
        for p, v in res_dict.items():
            m_chk = float(np.asarray(z_npz[f"main|all|{p}"], float).mean()) if z_npz is not None else float(v["mean"])
            m, lo, hi = get_ci(set_key, p, mean_check=m_chk)
            m_oth = float(other_dict[p]["mean"]) if other_dict is not None else None
            rows.append((p, m, lo, hi, m_oth))
            ROWS.append((f"ED5{letter}", title, "mean sensitivity (1st FP, analogs=FP)", shown(p),
                         f"{m:.4f}", f"{lo:.4f}", f"{hi:.4f}", ""))
            if other_dict is not None:
                vo, loo, hio = get_ci("swissprot other folds", p, mean_check=m_oth)
                ROWS.append((f"ED5{letter}", title, "mean sensitivity (1st FP, other-fold FP)", shown(p),
                             f"{vo:.4f}", f"{loo:.4f}", f"{hio:.4f}", ""))
        rows.sort(key=lambda r: -r[1])

        ax_h = 41.0 if len(rows) >= 9 else 28.5
        ax = S.axes_mm(fig, ax_x, 20.8, ax_w, ax_h, W, H)

        ys = np.arange(len(rows))
        for i, (p, m, lo, hi, m_oth) in enumerate(rows):
            col = STYLE[p][0]
            ic = is_icarus(p)
            ax.barh(i, m, height=0.64, color=col, alpha=0.90 if ic else 0.75, edgecolor="none", zorder=3)
            ax.plot([lo, hi], [i, i], color=S.INK, lw=0.75, zorder=4, solid_capstyle="butt")
            if m_oth is not None:
                ax.plot([m_oth], [i], marker="o", ms=3.4, mfc="white", mec=col, mew=0.95, zorder=5)
                val_str = f"{m:.3f} ({m_oth:.3f})"
            else:
                val_str = f"{m:.3f}"
            ax.text(1.03, i, val_str, ha="left", va="center", fontsize=5.0,
                    fontweight="bold" if ic else "normal",
                    color=S.INK if ic else S.INK2)

        ax.set_yticks(ys)
        ax.set_yticklabels([shown(r[0]) for r in rows], fontsize=5.0)
        for tl, r in zip(ax.get_yticklabels(), rows):
            if is_icarus(r[0]):
                tl.set_fontweight("bold")
                tl.set_color(S.INK)
            else:
                tl.set_color(S.INK2)
        ax.tick_params(axis="y", length=0, pad=2.0)
        ax.set_ylim(len(rows) - 0.45, -0.55)
        ax.set_xlim(0, 1.0)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["0.0", "0.5", "1.0"], fontsize=5.0)
        ax.set_xlabel("Mean sensitivity (1st FP)", fontsize=5.3)
        ax.spines["left"].set_color(S.INK2)
        ax.spines["left"].set_linewidth(0.5)

        if other_dict is not None:
            # Clean inline key in open space below Swiss-Prot's 6 bars
            fx_b, fy_b = S.f34_xy(123.0, 58.2, W, H)
            fig.add_artist(Rectangle((fx_b, fy_b - 0.85 / H), 2.6 / W, 1.7 / H,
                                     facecolor=BLUE, edgecolor="none", transform=fig.transFigure))
            S.note(fig, 126.5, 57.1, "Bar: FP = another superfamily (analogs = FP)", W, H, fontsize=5.0, color=S.INK)
            S.f34_glyph(fig, 124.3, 62.4, W, H, marker="o", color=BLUE, filled=False, ms=3.2, mew=0.9)
            S.note(fig, 126.5, 61.3, "(parentheses): FP = another fold (as Fig. 3c)", W, H, fontsize=5.0, color=S.INK2)

    # ------------------------------------------------------------------ Bottom row (d, e, f): Macro-averaged PR curves
    bot_specs = [
        ("d", 1.5, 11.5, "AF-dom-test-8k precision–recall", "Macro-averaged across 7,259 domain queries", dom_all, None),
        ("e", 61.5, 71.5, "AF-test-2k precision–recall", "Macro-averaged across 1,733 chain queries", chn_all, None),
        ("f", 121.5, 131.5, "Swiss-Prot precision–recall", "Macro-averaged (99 queries; FP in other fold)", sp_oth, sp_ana),
    ]

    for letter, lx, ax_x, title, sub_t, res_dict, alt_dict in bot_specs:
        S.letter(fig, lx, 72.0, letter, W, H)
        S.note(fig, lx + 4.0, 72.2, title, W, H, fontsize=6.0, fontweight="bold")
        S.note(fig, lx + 4.0, 75.8, sub_t, W, H, fontsize=5.0, color=S.INK2)

        ax = S.axes_mm(fig, ax_x, 81.2, 46.0, 48.0, W, H)

        auprc_list = []
        for p in DRAW_ORDER:
            if p == "LoL-align" or p not in res_dict:
                continue
            c = np.asarray(res_dict[p]["pr_curve"], float)
            if len(c):
                draw_curve(ax, c[:, 1], c[:, 0], p, lw=0.95, markevery=0.18, ms=2.2)
            au = float(res_dict[p]["pr_auc"])
            auprc_list.append((p, au))
            ROWS.append((f"ED5{letter}", title, "AUPRC (macro-averaged)", shown(p),
                         f"{au:.4f}", "", "",
                         ";".join(f"R@{k}={x:.4f}" for k, x in res_dict[p]["found_at"].items())))
        if "LoL-align" in res_dict:
            ROWS.append((f"ED5{letter}", title, "AUPRC (macro-averaged, raw LoL-score, omitted from curve)",
                         shown("LoL-align"), f"{float(res_dict['LoL-align']['pr_auc']):.4f}", "", "", ""))
        if alt_dict is not None:
            for p, v in alt_dict.items():
                if p != "LoL-align":
                    ROWS.append((f"ED5{letter}_analogs", title, "AUPRC (macro-averaged, analogs=FP)",
                                 shown(p), f"{float(v['pr_auc']):.4f}", "", "", ""))

        # Ranked AUPRC legend inside open lower-left whitespace (5.0 pt neutral dark ink)
        auprc_list.sort(key=lambda r: -r[1])
        dy = 0.056
        x_val = 0.565 if letter in ("d", "e") else 0.535
        ax.text(0.025, 0.035 + len(auprc_list) * dy + 0.012, "AUPRC",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=5.0, fontweight="bold", color=S.INK)
        for rank, (p, au) in enumerate(auprc_list):
            y_pos = 0.035 + (len(auprc_list) - 1 - rank) * dy
            col, ls, _, _, sname = STYLE[p]
            ic = is_icarus(p)
            ax.plot([0.025, 0.080], [y_pos + 0.020, y_pos + 0.020], color=col, ls=ls, lw=1.1,
                    transform=ax.transAxes, zorder=6)
            ax.text(0.095, y_pos, sname, transform=ax.transAxes, ha="left", va="bottom", fontsize=5.0,
                    fontweight="bold" if ic else "normal",
                    color=S.INK if ic else S.INK2, zorder=6)
            ax.text(x_val, y_pos, f"{au:.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=5.0,
                    fontweight="bold" if ic else "normal",
                    color=S.INK if ic else S.INK2, zorder=6)

        ax.set_xlim(0, 1.0)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.tick_params(axis="both", labelsize=5.0)
        ax.set_xlabel("Recall (macro-averaged)", fontsize=5.3)
        ax.set_ylabel("Precision" if letter == "d" else "", fontsize=5.3)

    S.note(fig, 5.5, 137.8,
           "Error bars in a–c show 95% query bootstrap CIs. Raw LoL-score is omitted from macro-averaged PR curves in d–f (unnormalized across queries; see LoL-align probability).\n"
           "In f, Swiss-Prot curves use the headline other-fold FP rule (same-fold-analog AUPRCs: 0.671–0.588) and terminate at each prefilter's recall ceiling (Extended Data Fig. 8a).",
           W, H, fontsize=5.0, color=S.INK2, linespacing=1.22)

    save_ed(fig, "ed5_h1_swissprot")
    print("Saved ed/ed5_h1_swissprot.{png,pdf,_preview.png}")


def main():
    build_ed4()
    build_ed5()
    tsv_path = OUT_ED / "ed4-5_values_as_drawn.tsv"
    with open(tsv_path, "w") as f:
        f.write("panel\tdataset\tmeasure\tprogram\tvalue\tci_low\tci_high\tnote\n")
        for r in ROWS:
            f.write("\t".join(str(x) for x in r) + "\n")
    print(f"Wrote {tsv_path} ({len(ROWS)} rows)")


if __name__ == "__main__":
    main()
