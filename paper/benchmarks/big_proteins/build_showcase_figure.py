#!/usr/bin/env python3
"""Extended Data Fig. 3 (NRJ final artwork specification): Giant Proteins Alignment Showcase & Benchmark.

Reads primary benchmark measurements directly from `research/big_proteins/results.tsv`
and watermark-free PyMOL renders from `research/big_proteins/renders/`.

Outputs:
  - paper/figures/out/ed_fig11.{pdf,png,_preview.png}
  - research/big_proteins/big_proteins_showcase.{pdf,png,_preview.png}
"""
import csv
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ICARUS_BENCHMARK_ROOT", HERE.parents[2]))
BASE = Path(os.environ.get("ICARUS_BIG_PROTEINS_DIR", ROOT / "research" / "big_proteins"))
FIG_OUT = Path(os.environ.get("ICARUS_FIG_OUT", HERE.parents[1] / "figures" / "out"))
RENDERS = BASE / "renders"
RESULTS_TSV = BASE / "results.tsv"

# ---------------------------------------------------------------- Palette (NRJ compliant: dark ink text, zero grid/hatch)
INK = "#1a1a1a"
INK2 = "#46453f"
HAIR = "#d6d4cf"
CARD_BG = "#F7F8FA"
CARD_EDGE = "#DFE3EA"
SUB_BG = "#FFFFFF"

COBALT = "#1D5FB8"        # ICARUS2 signature cobalt blue
NAVY = "#133F7B"
ORANGE = "#E8602C"        # Moved flexible body B2 / accent
TEAL = "#1F9485"          # US-align (flex) / co-moving body B1
PURPLE = "#7E6FA8"        # FATCAT flexible / KPAX border
SLATE = "#5F6878"         # US-align (rigid)
COOL_GREY = "#949BA8"     # TM-align
AMBER = "#D8962B"         # LoL-align
LIGHT_GREY = "#C5C3BC"    # Foldseek (3Di+AA)
SILVER = "#A8ADB8"        # Reseek
CORAL = "#C84B4B"         # DALI / failure / timeout outline & marker
ROSE_DISP = "#DA7070"     # Displaced rigid body in 3D

SANS = "Arial"
plt.rcParams.update({
    "font.family": SANS,
    "font.size": 5.5,
    "mathtext.fontset": "custom",
    "mathtext.rm": SANS,
    "mathtext.it": f"{SANS}:italic",
    "mathtext.bf": f"{SANS}:bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
    "axes.edgecolor": INK2,
    "axes.linewidth": 0.55,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
})

MM = 1.0 / 25.4
W, H = 180.0, 183.5  # NRJ full double-column width (180 mm) x <= 185 mm height


def fx(x): return x / W
def fy(y): return 1.0 - y / H


def add_ax_mm(fig, x, y, w, h):
    return fig.add_axes([x / W, 1.0 - (y + h) / H, w / W, h / H])


def draw_box_mm(fig, x, y, w, h, fc=CARD_BG, ec=CARD_EDGE, lw=0.6, rad=1.6, zorder=0):
    patch = FancyBboxPatch(
        (x / W, 1.0 - (y + h) / H), w / W, h / H,
        boxstyle=f"round,pad=0,rounding_size={rad / W:.4f}",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        transform=fig.transFigure, zorder=zorder,
    )
    fig.add_artist(patch)
    return patch


def txt(fig, x, y, s, size=5.5, weight="normal", color=INK, ha="left", va="top", style="normal", zorder=10):
    return fig.text(x / W, 1.0 - y / H, s, fontsize=size, fontweight=weight, color=color,
                    ha=ha, va=va, fontstyle=style, zorder=zorder)


def pill(fig, x, y, w, h, label, fc=SUB_BG, ec=COBALT, tc=INK, size=5.0, weight="bold", lw=0.6, zorder=12):
    draw_box_mm(fig, x, y, w, h, fc=fc, ec=ec, lw=lw, rad=0.9, zorder=zorder)
    txt(fig, x + w / 2.0, y + h / 2.0, label, size=size, weight=weight, color=tc, ha="center", va="center", zorder=zorder + 1)


def load_cropped_rgba(path, pad_px=12):
    im = Image.open(path).convert("RGBA")
    arr = np.array(im)
    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 12)
    if len(xs) == 0:
        return arr
    y0 = max(0, int(ys.min()) - pad_px)
    y1 = min(arr.shape[0], int(ys.max()) + pad_px + 1)
    x0 = max(0, int(xs.min()) - pad_px)
    x1 = min(arr.shape[1], int(xs.max()) + pad_px + 1)
    return arr[y0:y1, x0:x1]


def place_render(fig, path, x, y, w, h, pad_px=8, zorder=5):
    arr = load_cropped_rgba(path, pad_px=pad_px)
    ih, iw = arr.shape[:2]
    box_ar = w / h
    img_ar = iw / ih
    if img_ar > box_ar:
        dw = w
        dh = w / img_ar
    else:
        dh = h
        dw = h * img_ar
    ax = add_ax_mm(fig, x + (w - dw) / 2.0, y + (h - dh) / 2.0, dw, dh)
    ax.imshow(arr, interpolation="lanczos")
    ax.set_axis_off()
    ax.set_zorder(zorder)
    return ax


def load_results():
    rows = list(csv.DictReader(open(RESULTS_TSV), delimiter="\t"))
    by_pm = {(r["pair_id"], r["method"]): r for r in rows}
    return rows, by_pm


def main():
    _, by_pm = load_results()
    fig = plt.figure(figsize=(W * MM, H * MM), facecolor="white")

    # =========================================================================
    # TOP KEY STRIP (y = 1.4 .. 4.8 mm)
    # =========================================================================
    txt(fig, 3.5, 1.6, "3D superposition key", size=5.2, weight="bold", color=INK)
    key_items = [
        (29.0,  "#C2C1BE", "Fixed target chain"),
        (54.5,  COBALT,    "Primary body (B1 / B3)"),
        (84.5,  TEAL,      "Co-moving body (B1)"),
        (112.5, ORANGE,    "Moved body in ICARUS2 (B2)"),
        (147.5, ROSE_DISP, "Displaced in rigid fit"),
    ]
    for kx, col, lbl in key_items:
        fig.add_artist(Rectangle((fx(kx), fy(3.9)), 2.2 / W, 2.2 / H, facecolor=col, edgecolor=INK2,
                                 linewidth=0.35, transform=fig.transFigure, zorder=10))
        txt(fig, kx + 3.0, 1.75, lbl, size=5.0, color=INK2)

    # =========================================================================
    # TOP SECTION: 2x2 GIANT PROTEIN 3D SHOWCASE CARDS (y = 5.4 .. 88.2 mm)
    # =========================================================================
    CW, CH = 85.2, 40.6
    X0, X1 = 3.5, 91.3
    Y0, Y1 = 5.4, 47.6

    # ---------- Card a: RNF213 (4,534 x 4,529 aa) ----------
    draw_box_mm(fig, X0, Y0, CW, CH, fc=CARD_BG, ec=CARD_EDGE, lw=0.65, rad=1.8, zorder=1)
    txt(fig, X0 + 2.0, Y0 + 1.1, "a", size=8.0, weight="bold", color=INK)
    txt(fig, X0 + 5.6, Y0 + 1.5, "RNF213 (Mysterin) · Mouse vs Human", size=5.9, weight="bold", color=INK)
    txt(fig, X0 + CW - 2.0, Y0 + 1.7, "9T8H vs 9G09 · 4,534 × 4,529 aa", size=5.0, color=INK2, ha="right")

    # Left sub-frame: 3D render (1:1 aspect ratio preserved)
    draw_box_mm(fig, X0 + 1.8, Y0 + 5.5, 45.8, 30.0, fc=SUB_BG, ec=HAIR, lw=0.45, rad=1.2, zorder=2)
    place_render(fig, RENDERS / "rnf213_icarus.png", X0 + 2.3, Y0 + 6.0, 44.8, 29.0, pad_px=8, zorder=5)

    # Right sub-frame: 4.5k-aa single-core scale scoreboard
    sx, sy, sw, sh = X0 + 48.8, Y0 + 5.5, 34.6, 30.0
    draw_box_mm(fig, sx, sy, sw, sh, fc=SUB_BG, ec=HAIR, lw=0.45, rad=1.2, zorder=2)
    draw_box_mm(fig, sx + 0.9, sy + 0.8, sw - 1.8, 6.8, fc=SUB_BG, ec=COBALT, lw=0.8, rad=0.9, zorder=3)
    txt(fig, sx + 1.6, sy + 1.4, "ICARUS2 (1 core)", size=5.0, weight="bold", color=INK, zorder=4)
    txt(fig, sx + 1.6, sy + 4.3, "TM 0.875 · 6.0 s · 173 MB", size=5.0, weight="bold", color=INK, zorder=4)

    txt(fig, sx + 1.3, sy + 8.3, "Competitors (1 CPU core)", size=5.0, weight="bold", color=INK2, zorder=4)
    rnf_rows = [
        ("US-align",       "155 s (26×)",      False),
        ("KPAX rigid",     "176 s · 2.6 GB",   False),
        ("US-align flex",  "224 s (37×)",      False),
        ("FATCAT rigid",   "392 s · 2.3 GB",   False),
        ("TM-align",       ">600 s timeout",   True),
        ("DALI",           "crash (>320 SSE)", True),
    ]
    ry = sy + 11.2
    for nm, val, is_bad in rnf_rows:
        if is_bad:
            draw_box_mm(fig, sx + 0.9, ry - 0.35, sw - 1.8, 2.75, fc=SUB_BG, ec=CORAL, lw=0.55, rad=0.6, zorder=3)
        txt(fig, sx + 1.4, ry, nm, size=5.0, weight="bold" if is_bad else "normal",
            color=INK if is_bad else INK2, zorder=5)
        txt(fig, sx + sw - 1.4, ry, val, size=5.0, weight="bold" if is_bad else "normal",
            color=INK if is_bad else INK2, ha="right", zorder=5)
        ry += 3.05

    txt(fig, X0 + 2.0, Y0 + 36.4,
        r"9,063 combined aa: 4,245 aligned (2,919 $\leq$ 5 Å), 3.47 Å RMSD, $E = 4.9\times 10^{-15}$.",
        size=5.0, color=INK2)

    # ---------- Helper for 2-view flexible showcase cards (b, c, d) ----------
    def draw_flex_card(cx, cy, letter_ch, title, meta_right, rigid_img, icarus_img,
                       tm_rig, tm_flx, dtm_str, bodies_lbl, cpu_str, disp_note, footer):
        draw_box_mm(fig, cx, cy, CW, CH, fc=CARD_BG, ec=CARD_EDGE, lw=0.65, rad=1.8, zorder=1)
        txt(fig, cx + 2.0, cy + 1.1, letter_ch, size=8.0, weight="bold", color=INK)
        txt(fig, cx + 5.6, cy + 1.5, title, size=5.9, weight="bold", color=INK)
        txt(fig, cx + CW - 2.0, cy + 1.7, meta_right, size=5.0, color=INK2, ha="right")

        sub_w, sub_h = 40.0, 30.0
        lx, rx, sy_ = cx + 1.8, cx + 43.4, cy + 5.5
        # Left: Rigid
        draw_box_mm(fig, lx, sy_, sub_w, sub_h, fc=SUB_BG, ec=HAIR, lw=0.45, rad=1.2, zorder=2)
        txt(fig, lx + 1.5, sy_ + 0.9, "Rigid superposition", size=5.0, weight="bold", color=INK2, zorder=8)
        txt(fig, lx + sub_w - 1.5, sy_ + 0.9, f"TM {tm_rig}", size=5.0, weight="bold", color=INK, ha="right", zorder=8)
        place_render(fig, rigid_img, lx + 0.8, sy_ + 3.9, sub_w - 1.6, sub_h - 8.1, pad_px=6, zorder=5)
        pill(fig, lx + 1.2, sy_ + sub_h - 3.8, sub_w - 2.4, 3.1, disp_note,
             fc=SUB_BG, ec=CORAL, tc=INK, size=5.0, weight="normal", lw=0.55, zorder=9)

        # Right: ICARUS2 flexible
        draw_box_mm(fig, rx, sy_, sub_w, sub_h, fc=SUB_BG, ec=COBALT, lw=0.85, rad=1.2, zorder=2)
        txt(fig, rx + 1.5, sy_ + 0.9, f"ICARUS2 ({bodies_lbl})", size=5.0, weight="bold", color=INK, zorder=8)
        txt(fig, rx + sub_w - 1.5, sy_ + 0.9, f"TM {tm_flx}", size=5.0, weight="bold", color=INK, ha="right", zorder=8)
        place_render(fig, icarus_img, rx + 0.8, sy_ + 3.9, sub_w - 1.6, sub_h - 8.1, pad_px=6, zorder=5)
        pill(fig, rx + 1.2, sy_ + sub_h - 3.8, sub_w - 2.4, 3.1,
             f"{dtm_str} TM · {cpu_str} CPU (1 core)",
             fc=SUB_BG, ec=COBALT, tc=INK, size=5.0, weight="bold", lw=0.6, zorder=9)

        txt(fig, cx + 2.0, cy + 36.4, footer, size=5.0, color=INK2)

    # ---------- Card b: DNA-PKcs vs ATM (3,802 x 2,791 aa) ----------
    draw_flex_card(
        X1, Y0, "b", "DNA-PKcs vs ATM · Human PIKKs", "7SU3 vs 7NI5 · 3,802 × 2,791 aa",
        RENDERS / "dnapkcs_atm_rigid.png", RENDERS / "dnapkcs_atm_icarus.png",
        "0.482", "0.610", "+0.127", "3 bodies, non-seq.", "2.5 s",
        "Non-seq. HEAT placement (90 Å, 162°)",
        r"Non-sequential ($\mathrm{TM}_{\mathrm{conn}}=0.365$ = rigid), 14.7% seq. id., 118 MB; TM-align 576 s, DALI crash.",
    )

    # ---------- Card c: PRP8 Human vs Yeast (2,250 x 1,922 aa) ----------
    draw_flex_card(
        X0, Y1, "c", "PRP8 Spliceosome · Human vs Yeast", "6QDV vs 5LJ3 · 2,250 × 1,922 aa",
        RENDERS / "prp8_rigid.png", RENDERS / "prp8_icarus.png",
        "0.883", "0.974", "+0.091", "2 bodies", "1.7 s",
        "RNaseH domain B2 shifted 25 Å (76°)",
        r"1,876/1,922 aa (97.6%) $\leq$ 5 Å, 1.58 Å RMSD, 46 MB; TM-align 113 s (65×), DALI 60 s.",
    )

    # ---------- Card d: Piezo2 vs Piezo1 (1,817 x 1,498 aa) ----------
    draw_flex_card(
        X1, Y1, "d", "Piezo2 vs Piezo1 · Curved vs Flattened", "6KG7 vs 7WLU · 1,817 × 1,498 aa",
        RENDERS / "piezo_rigid.png", RENDERS / "piezo_icarus.png",
        "0.667", "0.810", "+0.143", "2 bodies", "1.3 s",
        "Pore & cap B2 tilted 33° (22 Å)",
        r"+270 aa $\leq$ 5 Å, 32 MB; US-align flex TM 0.799 (52 s, 42×), FATCAT flex 56 s (44×).",
    )

    # =========================================================================
    # ROW 3 — PANEL e: UNIFIED TM-SCORE ACROSS ALL 5 PAIRS (y = 90.0 .. 131.8)
    # =========================================================================
    EY = 90.0
    txt(fig, 3.5, EY, "e", size=8.0, weight="bold", color=INK)
    txt(fig, 7.3, EY + 0.3, "Alignment accuracy across all five giant single-chain pairs (unified TM-score, shorter-chain normalized)",
        size=6.0, weight="bold", color=INK)

    ax_e = add_ax_mm(fig, 12.0, EY + 9.2, 154.0, 26.2)

    pair_order = [
        ("piezo",       "Piezo2 vs Piezo1\n1,817 × 1,498 aa"),
        ("prp8",        "PRP8 (Hs vs Sc)\n2,250 × 1,922 aa"),
        ("dynein",      "Dynein-2 vs -1\n3,005 × 2,954 aa"),
        ("dnapkcs_atm", "DNA-PKcs vs ATM\n3,802 × 2,791 aa"),
        ("rnf213",      "RNF213 (Mm vs Hs)\n4,534 × 4,529 aa"),
    ]
    # (method_key, fill_color, is_open_bar, legend_label, legend_step_mm)
    bar_methods = [
        ("ICARUS2",           COBALT,     False, "ICARUS2",                14.5),
        ("US-align (flex)",   TEAL,       False, "US-align (flex)",        20.5),
        ("FATCAT flexible",   PURPLE,     False, "FATCAT flex",            17.5),
        ("KPAX flexible",     "#FFFFFF",  True,  "KPAX flex (15–78 seg.)", 26.8),
        ("US-align",          SLATE,      False, "US-align",               15.0),
        ("TM-align",          COOL_GREY,  False, "TM-align",               15.0),
        ("LoL-align",         AMBER,      False, "LoL-align",              15.8),
        ("Foldseek (3Di+AA)", LIGHT_GREY, False, "Foldseek (3Di+AA)",      23.2),
        ("DALI",              CORAL,      False, "DALI",                   12.0),
    ]

    n_m = len(bar_methods)
    bw = 0.088
    xs_g = np.arange(len(pair_order))

    # Functional threshold line only (no background gridlines)
    ax_e.axhline(0.50, color=INK2, linestyle="--", linewidth=0.6, zorder=1)
    ax_e.text(4.60, 0.50, "TM = 0.50", fontsize=5.0, color=INK2,
              ha="left", va="center", clip_on=False, zorder=6)

    for mi, (mname, col, is_open, leg_lbl, _) in enumerate(bar_methods):
        offset = (mi - (n_m - 1) / 2.0) * (bw + 0.008)
        for pi, (pid, _) in enumerate(pair_order):
            r = by_pm[(pid, mname)]
            x = xs_g[pi] + offset
            if r["status"] == "OK":
                val = float(r["tm_unified"])
                ec = NAVY if mname == "ICARUS2" else (PURPLE if is_open else "white")
                lw = 0.85 if is_open else (0.7 if mname == "ICARUS2" else 0.35)
                ax_e.bar(x, val, width=bw, color=col, edgecolor=ec, linewidth=lw,
                         zorder=3 if mname != "ICARUS2" else 4)
                if mname == "ICARUS2":
                    nb = int(r["n_bodies"])
                    lbl = f"{val:.2f}\n({nb}B)" if nb > 1 else f"{val:.2f}"
                    ax_e.text(x, val + 0.018, lbl, ha="center", va="bottom",
                              fontsize=5.0, fontweight="bold", color=INK, linespacing=0.95)
                elif mname == "KPAX flexible":
                    nb = int(r["n_bodies"])
                    ax_e.text(x, val + 0.018, f"{nb}B", ha="center", va="bottom",
                              fontsize=5.0, color=INK2)
            else:
                is_to = "TIMEOUT" in r["status"]
                ax_e.bar(x, 0.018, width=bw, color="white", edgecolor=CORAL, linewidth=0.6, zorder=3)
                ax_e.plot([x], [0.055], marker="^" if is_to else "X", ms=3.6,
                          color=CORAL, mec="white", mew=0.25, zorder=5)
                vlabel = ">600 s timeout" if is_to else "crash (>320 SSE)"
                ax_e.text(x, 0.11, vlabel, ha="center", va="bottom", rotation=90,
                          fontsize=5.0, color=INK2,
                          bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none"), zorder=6)

    ax_e.set_xticks(xs_g)
    ax_e.set_xticklabels([lbl for _, lbl in pair_order], fontsize=5.0)
    ax_e.set_ylim(0, 1.18)
    ax_e.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_e.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"], fontsize=5.0)
    ax_e.set_ylabel("Unified TM-score", fontsize=5.5, fontweight="bold")
    ax_e.set_xlim(-0.56, 4.56)
    ax_e.tick_params(axis="x", length=0, pad=2.5)

    # Compact horizontal legend right above Panel e plot area (zero hatching, zero coloured text)
    leg_x = 12.0
    leg_y = EY + 4.8
    for mname, col, is_open, leg_lbl, step_mm in bar_methods:
        fig.add_artist(Rectangle(
            (fx(leg_x), fy(leg_y + 2.1)), 2.4 / W, 2.1 / H,
            facecolor=col,
            edgecolor=NAVY if mname == "ICARUS2" else (PURPLE if is_open else INK2),
            linewidth=0.85 if is_open else (0.55 if mname == "ICARUS2" else 0.35),
            transform=fig.transFigure, zorder=10,
        ))
        txt(fig, leg_x + 3.0, leg_y, leg_lbl, size=5.0,
            weight="bold" if mname == "ICARUS2" else "normal",
            color=INK if mname == "ICARUS2" else INK2)
        leg_x += step_mm

    # =========================================================================
    # ROW 4 — PANEL f (RUNTIME SCALING) & PANEL g (PEAK RAM) (y = 134.0 .. 182.5)
    # =========================================================================
    FY = 134.0
    txt(fig, 3.5, FY, "f", size=8.0, weight="bold", color=INK)
    txt(fig, 7.3, FY + 0.3, "Single-core CPU runtime scaling (1.5k to 4.5k aa)", size=6.0, weight="bold", color=INK)

    ax_f = add_ax_mm(fig, 12.0, FY + 5.8, 66.5, 30.2)
    ax_f.set_yscale("log")
    # Functional timeout threshold line only (no background gridlines)
    ax_f.axhline(600.0, color=CORAL, linestyle="--", linewidth=0.75, zorder=2)
    ax_f.text(0.02, 700.0, "600 s single-core timeout", fontsize=5.0, color=INK2, va="bottom")

    f_pairs = ["piezo", "prp8", "dynein", "dnapkcs_atm", "rnf213"]
    f_x = np.arange(len(f_pairs))
    f_xlabels = ["Piezo\n1.8×1.5k", "PRP8\n2.3×1.9k", "Dynein\n3.0×3.0k", "PIKK\n3.8×2.8k", "RNF213\n4.5×4.5k"]

    line_specs = [
        ("TM-align",          COOL_GREY,  "-",  "s", 1.0,  "TM-align"),
        ("FATCAT flexible",   PURPLE,     "-",  "D", 1.0,  "FATCAT flex"),
        ("US-align (flex)",   TEAL,       "-",  "^", 1.0,  "US-align flex"),
        ("KPAX flexible",     "#9B88C7",  "--", "v", 0.9,  "KPAX flex"),
        ("Foldseek (TM)",     "#E58B58",  ":",  "o", 0.9,  "Foldseek TM"),
        ("LoL-align",         AMBER,      "-",  "p", 0.95, "LoL-align"),
        ("DALI",              CORAL,      "-",  "X", 1.0,  "DALI"),
        ("ICARUS2",           COBALT,     "-",  "o", 1.9,  "ICARUS2"),
        ("Foldseek (3Di+AA)", LIGHT_GREY, "--", ".", 0.9,  "Foldseek 3Di"),
        ("Reseek",            SILVER,     ":",  ".", 0.9,  "Reseek"),
    ]

    end_labels = []
    for mname, col, ls, mk, lw, short_lbl in line_specs:
        xs_ok, ys_ok = [], []
        for idx, pid in enumerate(f_pairs):
            r = by_pm[(pid, mname)]
            if r["status"] == "OK":
                xs_ok.append(idx)
                ys_ok.append(float(r["cpu_s"]))
            elif "TIMEOUT" in r["status"]:
                if xs_ok:
                    ax_f.plot([xs_ok[-1], idx], [ys_ok[-1], 600.0], color=col, linestyle=":", linewidth=0.95, zorder=3)
                ax_f.plot([idx], [600.0], marker="^", ms=4.6, mfc="white", mec=CORAL, mew=1.0, zorder=7)
            elif "ARRAY_LIMIT" in r["status"] or "CRASH" in r["status"]:
                x_off = 0.08 if idx == 4 else 0.0
                ax_f.plot([idx + x_off], [float(r["cpu_s"])], marker="x", ms=4.2, color=CORAL, mew=1.1, zorder=6)
        z = 8 if mname == "ICARUS2" else 4
        ms = 4.0 if mname == "ICARUS2" else 2.6
        ax_f.plot(xs_ok, ys_ok, color=col, linestyle=ls, linewidth=lw, marker=mk,
                  markersize=ms, mec="white" if mname == "ICARUS2" else col, mew=0.45, zorder=z)
        if mname == "ICARUS2":
            placements = [
                (0.0,  1.52, "bottom"),
                (1.0,  1.52, "bottom"),
                (2.0,  0.66, "top"),
                (3.0,  0.66, "top"),
                (3.85, 1.55, "bottom"),
            ]
            for (xi, mult, va_), yi in zip(placements, ys_ok):
                ax_f.text(xi, yi * mult, f"{yi:.1f}s", fontsize=5.0, fontweight="bold",
                          color=INK, ha="center", va=va_, zorder=9)
        if xs_ok and xs_ok[-1] == 4:
            end_labels.append((ys_ok[-1], short_lbl, col, ls, mk, mname == "ICARUS2"))
        elif mname == "TM-align":
            end_labels.append((600.0, "TM-align (>600s)", CORAL, ":", "^", False))
        elif mname == "DALI":
            ax_f.text(2.56, 9.6, "DALI × crash (≥3k aa)", fontsize=5.0, color=INK,
                      ha="center", va="center",
                      bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=CORAL, lw=0.55), zorder=8)
            ax_f.annotate("", xy=(2.03, 3.45), xytext=(2.36, 7.1),
                          arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.55, shrinkA=0, shrinkB=1), zorder=7)

    # Evenly spaced log-space direct labels on right margin of ax_f (x = 78.5 .. 101.0 mm)
    end_labels.sort(key=lambda t: t[0])
    log_slots = np.linspace(-0.34, 3.04, len(end_labels))
    for (raw_y, lbl, col, ls, mk, is_ic), lslot in zip(end_labels, log_slots):
        ty = 10.0 ** lslot
        ax_f.plot([4.06, 4.22], [raw_y, ty], color=col, linewidth=0.6, alpha=0.8, clip_on=False)
        ax_f.plot([4.26, 4.44], [ty, ty], color=col, linestyle=ls, linewidth=1.1 if not is_ic else 1.6, clip_on=False)
        ax_f.text(4.50, ty, lbl, fontsize=5.0, fontweight="bold" if is_ic else "normal",
                  color=INK if is_ic else INK2, va="center", ha="left", clip_on=False)

    ax_f.set_xticks(f_x)
    ax_f.set_xticklabels(f_xlabels, fontsize=5.0)
    ax_f.set_xlim(-0.25, 4.12)
    ax_f.set_ylim(0.25, 1550)
    ax_f.set_yticks([0.5, 1, 5, 10, 50, 100, 600])
    ax_f.set_yticklabels(["0.5", "1", "5", "10", "50", "100", "600"], fontsize=5.0)
    ax_f.set_ylabel("1-core CPU time (s, log)", fontsize=5.5, fontweight="bold")
    ax_f.tick_params(axis="x", length=2, pad=2)

    # Compact summary box beneath Panel f x-axis
    draw_box_mm(fig, 3.5, FY + 43.2, 97.5, 4.8, fc=SUB_BG, ec=COBALT, lw=0.6, rad=0.9, zorder=3)
    txt(fig, 52.25, FY + 45.6,
        "5-pair total CPU: ICARUS2 13.9 s vs US-align flex 376 s (27×), FATCAT flex 1,003 s (72×)",
        size=5.0, weight="bold", color=INK, ha="center", va="center", zorder=4)

    # ---------- Panel g: Peak memory footprint ----------
    GX = 104.5
    txt(fig, GX, FY, "g", size=8.0, weight="bold", color=INK)
    txt(fig, GX + 3.8, FY + 0.3, "Peak memory (RNF213, 4.5k × 4.5k aa)", size=6.0, weight="bold", color=INK)

    ax_g = add_ax_mm(fig, GX + 23.0, FY + 5.8, 48.0, 30.2)
    ax_g.set_xscale("log")

    ram_methods = [
        ("KPAX flexible",     "#DCD6EE",  "KPAX / flex"),
        ("FATCAT rigid",      "#998BBF",  "FATCAT rigid"),
        ("FATCAT flexible",   PURPLE,     "FATCAT flex"),
        ("LoL-align",         AMBER,      "LoL-align"),
        ("US-align (flex)",   TEAL,       "US-align / flex"),
        ("ICARUS2",           COBALT,     "ICARUS2"),
        ("TM-align",          COOL_GREY,  "TM-align*"),
        ("DALI",              "#F5E1E1",  "DALI (abort)"),
        ("Reseek",            SILVER,     "Reseek"),
        ("Foldseek (3Di+AA)", LIGHT_GREY, "Foldseek 3Di"),
    ]
    ys_g = np.arange(len(ram_methods))[::-1]
    for yi, (mname, col, lbl) in zip(ys_g, ram_methods):
        r_rnf = by_pm[("rnf213", mname)]
        all_rams = [float(by_pm[(p, mname)]["peak_ram_mb"]) for p in f_pairs if by_pm[(p, mname)]["peak_ram_mb"]]
        rmin = min(all_rams) if all_rams else None
        if r_rnf["peak_ram_mb"]:
            val = float(r_rnf["peak_ram_mb"])
        else:
            val = max(all_rams) if all_rams else 0.0
        is_ic = mname == "ICARUS2"
        is_ab = mname in ("DALI", "TM-align")
        ec = NAVY if is_ic else (CORAL if mname == "DALI" else (PURPLE if mname == "KPAX flexible" else "white"))
        ax_g.barh(yi, val, height=0.64, color=col, edgecolor=ec,
                  linewidth=0.75 if (is_ic or mname in ("DALI", "KPAX flexible")) else 0.4,
                  alpha=0.7 if mname == "TM-align" else 1.0, zorder=3 if not is_ic else 5)
        if rmin is not None and rmin < val * 0.92 and not is_ab:
            ax_g.plot([rmin, val], [yi, yi], color=INK, linewidth=0.65, zorder=6)
            ax_g.plot([rmin], [yi], marker="|", ms=3.2, color=INK, mew=0.75, zorder=6)
        vtxt = f"{val:,.0f} MB"
        if mname == "TM-align":
            vtxt = f"≥{val:.0f} MB (TO)"
        elif mname == "DALI":
            vtxt = f"{val:.0f} MB (×)"
        ax_g.text(val * 1.16, yi, vtxt, fontsize=5.0, fontweight="bold" if is_ic else "normal",
                  color=INK if is_ic else INK2, va="center", ha="left")

    ax_g.set_yticks(ys_g)
    ax_g.set_yticklabels([lbl for _, _, lbl in ram_methods], fontsize=5.0)
    for tick, (mname, _, _) in zip(ax_g.get_yticklabels(), ram_methods):
        if mname == "ICARUS2":
            tick.set_fontweight("bold")
            tick.set_color(INK)
        else:
            tick.set_color(INK2)
    ax_g.set_xlim(15, 29000)
    ax_g.set_xticks([20, 100, 500, 3000])
    ax_g.set_xticklabels(["20", "100", "500", "3,000"], fontsize=5.0)
    ax_g.set_xlabel("Peak RSS memory (MB, log; whisker = min)", fontsize=5.0, fontweight="bold", labelpad=2.0)
    ax_g.tick_params(axis="y", length=0, pad=2)
    ax_g.spines["left"].set_visible(True)
    ax_g.spines["left"].set_color(INK2)
    ax_g.spines["left"].set_linewidth(0.5)

    # Dedicated 2-line footnote below Panel g x-label
    txt(fig, GX, FY + 43.0,
        "*TM-align timed out (>600 s; 178 MB on PIKK).\nDALI aborted on import (>320 SSEs).",
        size=5.0, color=INK2)

    FIG_OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RESULTS_TSV, FIG_OUT / "ed_fig11_values.tsv")
    for stem_dir, stem_name in ((BASE, "big_proteins_showcase"), (FIG_OUT, "ed_fig11")):
        fig.savefig(stem_dir / f"{stem_name}.pdf", dpi=600, facecolor="white")
        fig.savefig(stem_dir / f"{stem_name}.png", dpi=600, facecolor="white")
        fig.savefig(stem_dir / f"{stem_name}_preview.png", dpi=200, facecolor="white")
    plt.close(fig)
    im = Image.open(FIG_OUT / "ed_fig11.png")
    print(f"Saved ed_fig11 & big_proteins_showcase ({im.size[0]}x{im.size[1]} px @ 600 DPI)", flush=True)


if __name__ == "__main__":
    main()
