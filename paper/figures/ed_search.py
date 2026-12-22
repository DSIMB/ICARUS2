#!/usr/bin/env python3
"""Extended Data Figs. 6, 7, 9 and Supplementary Figs. 2, 4, 5, 6 (ICARUS2 v2.21.0).

Reads authoritative Batch 5 search JSONs in `report/values/search_*.json` and writes:
  - figures_v221/ed/ed6_scope40.{png,pdf,_preview.png}             (ED Fig. 9: SCOPe40 consensus metafold)
  - figures_v221/ed/ed7_new_pdb.{png,pdf,_preview.png}             (ED Fig. 6: PDB-2025)
  - figures_v221/ed/ed8_scop40_sample.{png,pdf,_preview.png}       (Supp. Fig. 5: 250-query SCOP40 sample)
  - figures_v221/ed/ed9_alphafold.{png,pdf,_preview.png}           (ED Fig. 7: AlphaFold 99k reranking)
  - figures_v221/ed/supp1_scope40_weighted.{png,pdf,_preview.png}  (Supp. Fig. 4: SCOPe40 group-weighted)
  - figures_v221/ed/supp2_scop40_sample_weighted.{png,pdf,_preview.png} (Supp. Fig. 6: SCOP40 sample weighted)
  - figures_v221/ed/supp3_new_pdb_300.{png,pdf,_preview.png}       (Supp. Fig. 2: PDB-2025 300-query subset)
  - figures_v221/ed/ed6-9_search_values_as_drawn.tsv

NRJ Final Artwork compliance:
  - Exact 180.0 mm full-page width and <= 185.0 mm height (3-row stacked layout: a, b, c).
  - CID TrueType Arial (pdf.fonttype = 42, savefig.dpi = 600), standalone 8.0 pt bold lowercase
    panel letters (a, b, c), all other text strictly 5.0-7.0 pt, Sentence-case labels.
  - Wong (2011) / Okabe-Ito colourblind-safe palette paired with distinct linestyles and markers,
    zero coloured text, zero background gridlines.
"""
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

MM = 1.0 / 25.4
HERE = Path(__file__).resolve().parent
R = Path(os.environ.get("ICARUS_BENCHMARK_ROOT", HERE.parents[1]))
VAL_DIR = R / "report" / "values"
OUT = Path(os.environ.get("ICARUS_FIG_OUT", HERE / "out")) / "ed"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- Wong (2011) Colourblind-Safe Palette & Typography
INK = "#1a1a1a"
INK2 = "#46453f"
MUTED = "#76756f"
HAIR = "#d6d4cf"

NAVY = "#15437C"       # ICARUS2 (sensitive) — deep royal blue
BLUE = "#0072B2"       # ICARUS2 — Wong dark blue
SKY = "#56B4E9"        # ICARUS2 (E-value) — Wong sky blue
VERMILION = "#D55E00"  # LoL-align — Wong vermilion
ORANGE = "#E69F00"     # Foldseek — Wong orange
BLUISH_GRN = "#009E73" # Reseek — Wong bluish green
AMBER = "#D4A017"      # DALI — gold / amber
REDDISH_PR = "#CC79A7" # TM-align / US-align — Wong reddish purple
PLUM = "#762A83"       # KPAX — deep plum violet
CHARCOAL = "#595959"   # FATCAT flexible — warm charcoal
WARM_GREY = "#8C8C8C"  # FATCAT rigid — medium warm grey

# Every method has a unique (color, marker) pair for scatter c AND unique (color, linestyle) for curves a, b
STYLE = {
    "ICARUS + tree":            (NAVY,       "-",                      "s"),
    "ICARUS":                   (BLUE,       "-",                      "o"),
    "ICARUS (E-value)":         (SKY,        (0, (3.0, 1.5)),          "p"),
    "LoL-align":                (VERMILION,  "-",                      "*"),
    "LoL-align (probability)":  (VERMILION,  (0, (3.0, 1.5)),          "v"),
    "Foldseek":                 (ORANGE,     "-",                      "D"),
    "Reseek":                   (BLUISH_GRN, "-",                      "h"),
    "DALI":                     (AMBER,      (0, (1.3, 1.2)),          "o"),
    "TM-align":                 (REDDISH_PR, "-",                      "^"),
    "US-align -mm 7":           (REDDISH_PR, (0, (3.0, 1.5)),          ">"),
    "KPAX":                     (PLUM,       (0, (2.5, 1.4)),          "<"),
    "KPAX flexible":            (PLUM,       (0, (4.2, 1.3, 1.0, 1.3)),"P"),
    "FATCAT rigid":             (WARM_GREY,  (0, (2.5, 1.4)),          "d"),
    "FATCAT flexible":          (CHARCOAL,   "-",                      "X"),
}

SEARCH_PROGS = list(STYLE.keys())
MAIN_PROGS = ("ICARUS + tree", "ICARUS")

DISPLAY = {
    "ICARUS + tree":           "ICARUS2 (sensitive)",
    "ICARUS":                  "ICARUS2",
    "ICARUS (E-value)":        "ICARUS2 (E-value)",
    "LoL-align":               "LoL-align",
    "LoL-align (probability)": "LoL-align (probability)",
    "Foldseek":                "Foldseek",
    "Reseek":                  "Reseek",
    "DALI":                    "DALI",
    "TM-align":                "TM-align",
    "US-align -mm 7":          "US-align -mm 7",
    "KPAX":                    "KPAX",
    "KPAX flexible":           "KPAX flexible",
    "FATCAT rigid":            "FATCAT rigid",
    "FATCAT flexible":         "FATCAT flexible",
}

SHORT_LABEL = {
    "ICARUS + tree":           "ICARUS2 (sensitive)",
    "ICARUS":                  "ICARUS2",
    "ICARUS (E-value)":        "ICARUS2 (E)",
    "LoL-align":               "LoL-align",
    "LoL-align (probability)": "LoL (prob)",
    "Foldseek":                "Foldseek",
    "Reseek":                  "Reseek",
    "DALI":                    "DALI",
    "TM-align":                "TM-align",
    "US-align -mm 7":          "US-align -mm 7",
    "KPAX":                    "KPAX",
    "KPAX flexible":           "KPAX flex",
    "FATCAT rigid":            "FATCAT rigid",
    "FATCAT flexible":         "FATCAT flex",
}

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 5.8,
    "axes.titlesize": 6.3,
    "axes.labelsize": 5.7,
    "xtick.labelsize": 5.2,
    "ytick.labelsize": 5.2,
    "axes.edgecolor": INK2,
    "axes.linewidth": 0.5,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "xtick.major.pad": 1.6,
    "ytick.major.pad": 1.6,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
})


def axes_mm(fig, x, y, w, h, W, H):
    return fig.add_axes([x / W, 1.0 - (y + h) / H, w / W, h / H])


def letter_mm(fig, x, y, s, W, H):
    fig.text(x / W, 1.0 - y / H, s, fontsize=8.0, fontweight="bold", color=INK, va="top", ha="left")


def disp(p):
    return DISPLAY.get(p, re.sub(r"\bICARUS\b(?!2)", "ICARUS2", p))


def prog_mean(rec):
    v = np.asarray(rec["per_query"], float)
    if "weights" in rec:
        return float(np.average(v, weights=rec["weights"]))
    return float(v.mean())


def cum_xy(rec):
    v = np.asarray(rec["per_query"], float)
    if len(v) == 0:
        return np.array([]), np.array([])
    o = np.argsort(-v, kind="stable")
    s = v[o]
    if "weights" in rec:
        w = np.asarray(rec["weights"], float)[o]
        x = (np.cumsum(w) - w) / max(w.sum() - w[-1], 1e-300)
    else:
        x = np.arange(len(s)) / max(1, len(s) - 1)
    return x, s


def draw_curve(ax, x, y, p, every=0.12):
    c, ls, mk = STYLE[p]
    lw = 1.05 if p in MAIN_PROGS else 0.75
    ms = 4.2 if mk == "*" else 2.5
    ax.plot(
        x, y, color=c, linestyle=ls, linewidth=lw, marker=mk,
        markersize=ms, markevery=every, markeredgewidth=0.25 if p in MAIN_PROGS else 0.0,
        markeredgecolor="white" if p in MAIN_PROGS else c,
        zorder=7 if p == "ICARUS + tree" else (6 if p == "ICARUS" else 3),
    )


def draw_panel_a(ax, data, lv, title, xmin=0.0, xlabel="Fraction of queries",
                 show_ylabel=True, n_cols=4):
    for p in data:
        x, s = cum_xy(data[p][lv])
        draw_curve(ax, x, s, p, every=0.12)
    ax.set_xlim(xmin, 1.005)
    ax.set_ylim(-0.02, 1.025)
    ax.set_xlabel(xlabel, fontsize=5.6, labelpad=2.0)
    if show_ylabel:
        ax.set_ylabel("Sensitivity up to first FP", fontsize=5.8, labelpad=2.4)
    ax.set_title(title, loc="left", fontsize=6.3, fontweight="bold", color=INK, pad=3.2)
    ax.grid(False)
    if xmin >= 0.45:
        step = 0.1
        ticks = np.round(np.arange(xmin, 1.001, step), 2)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:.1f}" for t in ticks])


def draw_panel_b(ax, data, lv, title, xmin=0.0, show_ylabel=True, n_cols=4):
    for p in data:
        rec = data[p][lv]
        draw_curve(ax, rec["recall"], rec["precision"], p, every=0.14)
    ax.set_xlim(xmin, 1.005)
    ax.set_ylim(-0.01, 1.025)
    ax.set_xlabel("Recall", fontsize=5.6, labelpad=2.0)
    if show_ylabel:
        ax.set_ylabel("Precision", fontsize=5.8, labelpad=2.4)
    ax.set_title(title, loc="left", fontsize=6.3, fontweight="bold", color=INK, pad=3.2)
    ax.grid(False)
    if xmin >= 0.34:
        if xmin == 0.40:
            ticks = [0.4, 0.6, 0.8, 1.0] if n_cols == 4 else [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        elif xmin == 0.35:
            ticks = [0.4, 0.6, 0.8, 1.0]
        else:
            ticks = np.round(np.arange(xmin, 1.001, 0.1), 2)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:.1f}" for t in ticks])


def choose_labels(pts_dict, bench, lv):
    """Select 4-5 key programs to label directly in a faceted Panel c mini-scatter."""
    chosen = []
    for p in ("ICARUS + tree", "ICARUS"):
        if p in pts_dict:
            chosen.append(p)
    lol_cands = [p for p in ("LoL-align (probability)", "LoL-align") if p in pts_dict]
    if lol_cands:
        best_lol = max(lol_cands, key=lambda p: pts_dict[p][0] + pts_dict[p][1])
        chosen.append(best_lol)
    if "Foldseek" in pts_dict:
        chosen.append("Foldseek")
    extras = ["DALI", "TM-align", "KPAX"] if bench != "partB" else ["KPAX", "DALI"]
    for ex in extras:
        if ex in pts_dict and ex not in chosen:
            ex_x, ex_y = pts_dict[ex]
            xs = [v[0] for v in pts_dict.values()]
            ys = [v[1] for v in pts_dict.values()]
            rx = max(max(xs) - min(xs), 0.05)
            ry = max(max(ys) - min(ys), 0.05)
            min_d = min(np.hypot((ex_x - pts_dict[c][0]) / rx, (ex_y - pts_dict[c][1]) / ry) for c in chosen)
            if min_d > 0.15:
                chosen.append(ex)
                break
    return chosen


MANUAL_LABEL_OFFSETS = {
    ("scope40_weighted", "family", "ICARUS"):      (-0.015, -0.115, "center", "top"),
    ("partB", "other folds", "ICARUS"):            (-0.080,  0.095, "right",  "bottom"),
}


def place_scatter_labels(ax, all_pts, label_progs, xlim, ylim, ax_w_mm, ax_h_mm,
                         tight_cluster=False, bench="", lv=""):
    """Collision-free direct text label placement using exact physical mm bounding boxes and dark ink."""
    x0, x1 = xlim
    y0, y1 = ylim
    dx_span = max(x1 - x0, 1e-6)
    dy_span = max(y1 - y0, 1e-6)

    def to_f(x, y):
        return (x - x0) / dx_span, (y - y0) / dy_span

    all_f = {p: to_f(x, y) for p, (x, y) in all_pts.items()}

    fsize = 5.0 if ax_w_mm < 40.0 else 5.2
    box_h = (fsize * 0.3528 * 1.30 + 0.55) / ax_h_mm

    offsets = [
        (-0.048,  0.055, "right",  "bottom"),
        ( 0.048, -0.055, "left",   "top"),
        (-0.048, -0.055, "right",  "top"),
        ( 0.048,  0.055, "left",   "bottom"),
        (-0.060,  0.000, "right",  "center"),
        ( 0.060,  0.000, "left",   "center"),
        ( 0.000,  0.085, "center", "bottom"),
        ( 0.000, -0.085, "center", "top"),
        ( 0.065, -0.095, "left",   "top"),
        ( 0.080, -0.030, "left",   "center"),
        (-0.085,  0.095, "right",  "bottom"),
        ( 0.075,  0.090, "left",   "bottom"),
        (-0.110,  0.085, "right",  "bottom"),
        ( 0.105, -0.100, "left",   "top"),
        (-0.115, -0.095, "right",  "top"),
        ( 0.105,  0.090, "left",   "bottom"),
        (-0.155,  0.035, "right",  "center"),
        (-0.155, -0.065, "right",  "top"),
        ( 0.145, -0.065, "left",   "top"),
        (-0.205,  0.075, "right",  "bottom"),
        (-0.205, -0.125, "right",  "top"),
        ( 0.015, -0.165, "center", "top"),
        (-0.065, -0.175, "right",  "top"),
        ( 0.065, -0.170, "left",   "top"),
        (-0.095,  0.155, "right",  "bottom"),
        (-0.160,  0.140, "right",  "bottom"),
        (-0.180, -0.165, "right",  "top"),
        ( 0.130, -0.150, "left",   "top"),
    ]

    def make_rect(lx, ly, w, h, ha, va):
        if ha == "right":
            rx0, rx1 = lx - w, lx
        elif ha == "left":
            rx0, rx1 = lx, lx + w
        else:
            rx0, rx1 = lx - w / 2.0, lx + w / 2.0
        if va == "bottom":
            ry0, ry1 = ly, ly + h
        elif va == "top":
            ry0, ry1 = ly - h, ly
        else:
            ry0, ry1 = ly - h / 2.0, ly + h / 2.0
        return (rx0, ry0, rx1, ry1)

    def overlap_area(r1, r2, pad_x=0.018, pad_y=0.020):
        ox = max(0.0, min(r1[2], r2[2]) - max(r1[0], r2[0]) + pad_x)
        oy = max(0.0, min(r1[3], r2[3]) - max(r1[1], r2[1]) + pad_y)
        return ox * oy

    def seg_point_dist(ax_, ay_, bx_, by_, cx_, cy_):
        vx, vy = bx_ - ax_, by_ - ay_
        l2 = vx * vx + vy * vy
        if l2 < 1e-9:
            return np.hypot(cx_ - ax_, cy_ - ay_)
        t = np.clip(((cx_ - ax_) * vx + (cy_ - ay_) * vy) / l2, 0.12, 0.95)
        return np.hypot(cx_ - (ax_ + t * vx), cy_ - (ay_ + t * vy))

    def segs_cross(a1, a2, b1, b2):
        def ccw(p, q, r):
            return (r[1] - p[1]) * (q[0] - p[0]) > (q[1] - p[1]) * (r[0] - p[0])
        return (ccw(a1, b1, b2) != ccw(a2, b1, b2)) and (ccw(a1, a2, b1) != ccw(a1, a2, b2))

    def seg_hits_rect(p1, p2, r):
        rx0, ry0, rx1, ry1 = r
        edges = [
            ((rx0, ry0), (rx1, ry0)),
            ((rx1, ry0), (rx1, ry1)),
            ((rx1, ry1), (rx0, ry1)),
            ((rx0, ry1), (rx0, ry0)),
        ]
        return any(segs_cross(p1, p2, e1, e2) for e1, e2 in edges)

    pt_rx = 1.45 / ax_w_mm
    pt_ry = 1.45 / ax_h_mm

    placed = []
    for p in label_progs:
        px, py = all_f[p]
        lbl = SHORT_LABEL[p]
        is_main = p in MAIN_PROGS
        char_mm = (0.53 if is_main else 0.49) * fsize * 0.3528
        w = (len(lbl) * char_mm + 0.95) / ax_w_mm
        h = box_h

        if (bench, lv, p) in MANUAL_LABEL_OFFSETS:
            ox, oy, ha, va = MANUAL_LABEL_OFFSETS[(bench, lv, p)]
            lx, ly = px + ox, py + oy
            rect = make_rect(lx, ly, w, h, ha, va)
            placed.append([p, lx, ly, ha, va, rect, lbl])
            continue

        best = None
        for ox, oy, ha, va in offsets:
            lx = px + ox
            ly = py + oy
            rect = make_rect(lx, ly, w, h, ha, va)
            oob = (
                max(0.0, 0.02 - rect[0]) + max(0.0, rect[2] - 0.985) +
                max(0.0, 0.03 - rect[1]) + max(0.0, rect[3] - 0.965)
            )
            lab_ov = sum(overlap_area(rect, pr[5], pad_x=0.022, pad_y=0.024) for pr in placed)
            pt_ov = 0.0
            line_cross = 0.0
            lc_rad = 0.065 if tight_cluster else 0.045
            for op, (mx, my) in all_f.items():
                pr = (mx - pt_rx, my - pt_ry, mx + pt_rx, my + pt_ry)
                pt_ov += overlap_area(rect, pr, pad_x=0.010, pad_y=0.010)
                if op != p:
                    d_seg = seg_point_dist(px, py, lx, ly, mx, my)
                    if d_seg < lc_rad:
                        line_cross += (lc_rad - d_seg)
            seg_x = sum(
                1.0 for pr in placed
                if segs_cross((px, py), (lx, ly), all_f[pr[0]], (pr[1], pr[2]))
            )
            rect_hit = sum(
                1.0 for pr in placed
                if seg_hits_rect((px, py), (lx, ly), pr[5]) or seg_hits_rect(all_f[pr[0]], (pr[1], pr[2]), rect)
            )
            dist = np.hypot(ox, oy)
            score = (
                400.0 * oob
                + 4500.0 * lab_ov
                + 1400.0 * pt_ov
                + (180.0 if tight_cluster else 45.0) * line_cross
                + 300.0 * seg_x
                + 120.0 * rect_hit
                + 0.85 * dist
            )
            if best is None or score < best[0]:
                best = (score, lx, ly, ha, va, rect, lbl)
        _, lx, ly, ha, va, rect, lbl = best
        dx_fix = max(0.0, 0.02 - rect[0]) - max(0.0, rect[2] - 0.985)
        dy_fix = max(0.0, 0.03 - rect[1]) - max(0.0, rect[3] - 0.965)
        lx += dx_fix
        ly += dy_fix
        rect = make_rect(lx, ly, w, h, ha, va)
        placed.append([p, lx, ly, ha, va, rect, lbl])

    for p, lx, ly, ha, va, rect, lbl in placed:
        is_main = p in MAIN_PROGS
        tx = x0 + lx * dx_span
        ty = y0 + ly * dy_span
        ax.annotate(
            lbl,
            xy=all_pts[p],
            xytext=(tx, ty),
            ha=ha, va=va,
            fontsize=fsize,
            fontweight="bold" if is_main else "normal",
            color=INK if is_main else INK2,
            bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.86),
            arrowprops=dict(
                arrowstyle="-",
                color=INK2 if is_main else MUTED,
                lw=0.45 if is_main else 0.40,
                alpha=0.85,
                shrinkA=0.8,
                shrinkB=2.6,
            ),
            zorder=9 if is_main else 8,
            clip_on=True,
        )


def draw_panel_c_facet(ax, data, lv, title, bench, ax_w_mm, ax_h_mm, show_ylabel=True):
    """Draw one faceted mini-scatter (exact legend markers, tight zoom, dark-ink callouts, no gridlines)."""
    pts = {}
    for p in data:
        pts[p] = (prog_mean(data[p][lv]), float(data[p][lv]["auc"]))

    xs = [v[0] for v in pts.values()]
    ys = [v[1] for v in pts.values()]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    xspan = max(xmax - xmin, 0.06)
    yspan = max(ymax - ymin, 0.06)
    rpad = 0.34 if bench == "partB" else 0.20
    tpad = 0.25 if bench == "partB" else 0.20
    lpad = 0.20 if ax_w_mm < 40.0 else 0.15
    bpad = 0.16
    xlim = (max(0.0, xmin - lpad * xspan), min(1.02, xmax + rpad * xspan))
    ylim = (max(0.0, ymin - bpad * yspan), min(1.025, ymax + tpad * yspan))

    # Functional reference crosshair on top ICARUS2 point
    ref_p = "ICARUS + tree" if "ICARUS + tree" in pts else "ICARUS"
    rx, ry = pts[ref_p]
    rc = STYLE[ref_p][0]
    ax.axvline(rx, color=rc, linestyle="--", linewidth=0.50, alpha=0.38, zorder=2)
    ax.axhline(ry, color=rc, linestyle="--", linewidth=0.50, alpha=0.38, zorder=2)

    compact = (ax_w_mm < 40.0)
    for p, (x, y) in pts.items():
        c, _, mk = STYLE[p]
        is_main = p in MAIN_PROGS
        sz = (54 if mk == "*" else 24) * (1.30 if is_main else 1.0)
        if compact:
            sz *= 0.88
        ax.scatter(
            [x], [y], marker=mk, s=sz, color=c,
            edgecolors="white", linewidths=0.50 if is_main else 0.38,
            zorder=7 if p == "ICARUS + tree" else (6 if p == "ICARUS" else 4),
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(False)
    ax.set_title(title, loc="left", fontsize=6.3, fontweight="bold", color=INK, pad=3.2)
    ax.tick_params(labelsize=5.1 if compact else 5.2, length=1.9, pad=1.5)
    ax.locator_params(axis="x", nbins=4)
    ax.locator_params(axis="y", nbins=4)
    ax.set_xlabel("Mean sensitivity up to first FP", fontsize=5.4 if compact else 5.6, labelpad=2.0)
    if show_ylabel:
        ax.set_ylabel("AUPRC", fontsize=5.8, labelpad=2.4)

    lbl_progs = choose_labels(pts, bench, lv)
    place_scatter_labels(
        ax, pts, lbl_progs, xlim, ylim, ax_w_mm, ax_h_mm,
        tight_cluster=(bench == "partB"), bench=bench, lv=lv,
    )


def draw_top_legend_mm(fig, progs, W, H, y_top=1.8, ncol=5, row_h=3.5):
    """Multi-column top method legend in exact mm coordinates with dark neutral ink text."""
    x_left, x_right = 3.5, W - 2.5
    col_w = (x_right - x_left) / ncol
    for idx, p in enumerate(progs):
        r = idx // ncol
        c_i = idx % ncol
        col, ls, mk = STYLE[p]
        is_ic = p.startswith("ICARUS")
        x0 = x_left + c_i * col_w
        yc = y_top + r * row_h + 1.25
        fx0, fy = x0 / W, 1.0 - yc / H
        fx1 = (x0 + 5.6) / W
        fm = (x0 + 2.8) / W
        fig.add_artist(Line2D([fx0, fx1], [fy, fy], color=col, ls=ls, lw=1.05 if is_ic else 0.85,
                              transform=fig.transFigure))
        fig.add_artist(Line2D([fm], [fy], color=col, marker=mk, ms=4.2 if mk == "*" else 3.1,
                              mec="white" if p in MAIN_PROGS else col,
                              mew=0.35 if p in MAIN_PROGS else 0.0,
                              ls="none", transform=fig.transFigure))
        fig.text(
            (x0 + 6.6) / W, 1.0 - (yc - 1.1) / H, disp(p),
            fontsize=5.3, fontweight="bold" if is_ic else "normal",
            color=INK if is_ic else INK2, va="top", ha="left",
        )


def load_bench(bench):
    """Load and filter one benchmark JSON identically for plotting and as-drawn TSV (strictly pairwise)."""
    raw = json.load(open(VAL_DIR / f"search_{bench}.json"))
    raw.pop("ICARUS + graph", None)
    raw.pop("ICARUS + tree", None)

    drop_kpax_flex = bench in ("scope40", "scop40_sample", "scope40_weighted", "scop40_sample_weighted")
    data = {}
    for p in SEARCH_PROGS:
        if p in raw and not (drop_kpax_flex and p == "KPAX flexible"):
            data[p] = raw[p]
    return data


def build_figure(bench, levels, names, out_stem, weighted=False, xmins_a=None, xmins_b=None):
    """Build one complete 180.0 mm x <= 185.0 mm figure (rows a, b, and c stacked cleanly)."""
    xmins_a = xmins_a or {}
    xmins_b = xmins_b or {}

    data = load_bench(bench)
    progs = list(data.keys())
    n = len(levels)

    ncol_leg = 6 if len(progs) <= 12 else 5
    leg_rows = int(np.ceil(len(progs) / ncol_leg))

    W_mm = 180.0
    leg_band = 2.0 + leg_rows * 3.5 + 1.4
    H_mm = 176.5 if leg_rows == 2 else 180.0  # strictly <= 185.0 mm

    fig = plt.figure(figsize=(W_mm * MM, H_mm * MM), facecolor="white")
    draw_top_legend_mm(fig, progs, W_mm, H_mm, y_top=1.8, ncol=ncol_leg, row_h=3.5)
    fig.add_artist(Line2D([3.0 / W_mm, (W_mm - 3.0) / W_mm],
                          [1.0 - leg_band / H_mm, 1.0 - leg_band / H_mm],
                          color=HAIR, lw=0.5, transform=fig.transFigure))

    if n == 4:
        x_left, x_right, col_gap = 11.8, 177.8, 8.0
    elif n == 3:
        x_left, x_right, col_gap = 12.2, 177.6, 9.8
    else:
        x_left, x_right, col_gap = 13.0, 177.0, 14.0

    ax_w = (x_right - x_left - col_gap * (n - 1)) / n
    y_off = 0.0 if leg_rows == 2 else 3.5

    ya_let, ya_ax, ha_ax = 11.8 + y_off, 16.6 + y_off, 41.2
    yb_let, yb_ax, hb_ax = 67.8 + y_off, 72.6 + y_off, 41.2
    yc_let, yc_ax, hc_ax = 123.8 + y_off, 128.6 + y_off, 38.8

    letter_mm(fig, 1.2, ya_let, "a", W_mm, H_mm)
    letter_mm(fig, 1.2, yb_let, "b", W_mm, H_mm)
    letter_mm(fig, 1.2, yc_let, "c", W_mm, H_mm)

    xlabel_a = "Cumulative group-weight share" if weighted else "Fraction of queries"

    for k, lv in enumerate(levels):
        xk = x_left + k * (ax_w + col_gap)

        axa = axes_mm(fig, xk, ya_ax, ax_w, ha_ax, W_mm, H_mm)
        draw_panel_a(
            axa, data, lv, names[k],
            xmin=xmins_a.get(lv, 0.0),
            xlabel=xlabel_a,
            show_ylabel=(k == 0),
            n_cols=n,
        )

        axb = axes_mm(fig, xk, yb_ax, ax_w, hb_ax, W_mm, H_mm)
        draw_panel_b(
            axb, data, lv, names[k],
            xmin=xmins_b.get(lv, 0.0),
            show_ylabel=(k == 0),
            n_cols=n,
        )

        axc = axes_mm(fig, xk, yc_ax, ax_w, hc_ax, W_mm, H_mm)
        draw_panel_c_facet(
            axc, data, lv, names[k], bench,
            ax_w_mm=ax_w, ax_h_mm=hc_ax,
            show_ylabel=(k == 0),
        )

    out_pdf = OUT / f"{out_stem}.pdf"
    out_png = OUT / f"{out_stem}.png"
    out_prv = OUT / f"{out_stem}_preview.png"
    fig.savefig(out_pdf, facecolor="white")
    fig.savefig(out_png, dpi=600, facecolor="white")
    fig.savefig(out_prv, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_pdf.name}, {out_png.name} ({W_mm:.1f} x {H_mm:.1f} mm)", flush=True)
    return data


def main():
    CONFIGS = [
        dict(
            bench="scope40",
            out_stem="ed6_scope40",
            levels=["family", "superfamily", "fold", "metafold"],
            names=["Family", "Superfamily", "Fold", "Metafold"],
            weighted=False,
            xmins_a={"family": 0.50},
            xmins_b={"family": 0.35},
        ),
        dict(
            bench="scope40_weighted",
            out_stem="supp1_scope40_weighted",
            levels=["family", "superfamily", "fold", "metafold"],
            names=["Family", "Superfamily", "Fold", "Metafold"],
            weighted=True,
            xmins_a={"family": 0.60},
            xmins_b={"family": 0.40},
        ),
        dict(
            bench="scop40_sample",
            out_stem="ed8_scop40_sample",
            levels=["family", "superfamily", "fold"],
            names=["Family", "Superfamily", "Fold"],
            weighted=False,
            xmins_a={"family": 0.60},
            xmins_b={"family": 0.60},
        ),
        dict(
            bench="scop40_sample_weighted",
            out_stem="supp2_scop40_sample_weighted",
            levels=["family", "superfamily", "fold"],
            names=["Family", "Superfamily", "Fold"],
            weighted=True,
            xmins_a={"family": 0.60},
            xmins_b={"family": 0.60},
        ),
        dict(
            bench="partA",
            out_stem="ed7_new_pdb",
            levels=["headline", "clean"],
            names=["FP in another ECOD X-group", "Agreed labels"],
            weighted=False,
        ),
        dict(
            bench="partA300",
            out_stem="supp3_new_pdb_300",
            levels=["headline", "clean"],
            names=["FP in another ECOD X-group", "Agreed labels"],
            weighted=False,
        ),
        dict(
            bench="partB",
            out_stem="ed9_alphafold",
            levels=["other folds", "look-alikes"],
            names=["FP in another fold", "Same-fold analogs as FP"],
            weighted=False,
        ),
    ]

    for cfg in CONFIGS:
        build_figure(**cfg)

    rows_out = ["benchmark\tlevel\tprogram\tfirst_fp_mean\tlow\thigh\tpr_auc"]
    for cfg in CONFIGS:
        b = cfg["bench"]
        d = load_bench(b)
        lv_map = dict(zip(cfg["levels"], cfg["names"]))
        for prog, lvs in d.items():
            p_disp = disp(prog)
            for lv in cfg["levels"]:
                v = lvs.get(lv)
                if isinstance(v, dict) and "mean" in v:
                    rows_out.append("\t".join([
                        b, lv_map[lv], p_disp,
                        f"{v['mean']:.6f}",
                        f"{v.get('low', '')}",
                        f"{v.get('high', '')}",
                        f"{v.get('auc', '')}",
                    ]))
    (OUT / "ed6-9_search_values_as_drawn.tsv").write_text("\n".join(rows_out) + "\n")
    print("ALL 7 FIGURES + ed6-9_search_values_as_drawn.tsv REGENERATED CLEANLY!", flush=True)


if __name__ == "__main__":
    main()
