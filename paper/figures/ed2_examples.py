#!/usr/bin/env python3
"""Extended Data Fig. 2 (NRJ final artwork specification — Structured Matrix Heatmap).

Two-panel structured matrix heatmap:
  a  TM-score (shorter-chain normalized, 0.00–1.00) across 14 methods × 8 challenging pairs + Mean (8 pairs).
  b  Reference residue pairs recovered (%) across 14 methods × the 6 pairs with references + Mean (6 pairs),
     cleanly grouped under 3 balanced 2-column challenge brackets (omitting Lectins and NarL / RcsB,
     which are evaluated by TM-score in panel a only).

Rows (14 methods) are grouped into 4 bands with colored left accent strips:
  ICARUS2 (cobalt) | Permutation (coral) | Flexible (emerald) | Rigid (slate, sorted by mean TM).
Columns (8 pairs) are grouped under 3 top brackets by structural challenge:
  Circular permutation | Domain swap & non-seq. | Hinge & multi-domain.

Reads primary v2.21.0 data from paper/figures/out/ed/examples_root_v221/{ex*/scores.tsv,ex5_bcl11a_fingers/models_summary.tsv}.
Writes: paper/figures/out/ed/ed2_examples.{png,pdf,_preview.png} and paper/figures/out/ed2_examples_values.tsv.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle
import numpy as np

import nmstyle as S
import v221common as C

HERE = Path(__file__).resolve().parent
OUT_ROOT = Path(S.OUT)
ED_OUT = OUT_ROOT / "ed"
ED_OUT.mkdir(parents=True, exist_ok=True)
DATA_ROOT = Path(C.asset_dir("ed/examples_root_v221"))

# ---------------------------------------------------------------- Nature Research Journals palette & fonts
INK = "#1a1a1a"
INK2 = "#46453f"
HAIR = "#d6d4cf"

COBALT = "#1D5FB8"       # ICARUS2 accent strip
CORAL = "#E8602C"        # Permutation (TM-align -cp) accent strip
EMERALD = "#1F9485"      # Flexible accent strip
SLATE = "#7A8291"        # Rigid accent strip

CMAP = LinearSegmentedColormap.from_list(
    "nb_cobalt",
    ["#F8FAFD", "#E6EFFA", "#B8D4F5", "#6EA6E6", "#2B6EC6", "#184C96"],
    N=256,
)

SANS = "Arial"
plt.rcParams.update({
    "font.family": SANS,
    "mathtext.fontset": "custom",
    "mathtext.rm": SANS,
    "mathtext.it": f"{SANS}:italic",
    "mathtext.bf": f"{SANS}:bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
})


def lum(c):
    r, g, b = to_rgb(c)
    f = lambda u: u / 12.92 if u <= 0.03928 else ((u + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


# ---------------------------------------------------------------- Columns grouped by 3 structural challenges
COLS = [
    # Circular permutation (0..2)
    ("ex1_lectin_cp",          "Lectins\n(ConA / Pea)",     "cp"),
    ("ex2_saposin_cp",         "Saposins\n(swap / CP)",     "cp"),
    ("ex2b_mtase_cp",          "DNA MTases\n(CP + ins.)",   "cp"),
    # Domain swap & non-sequential (3..4)
    ("ex3_sh3_sh2_order",      "SH3–SH2\n(ABL1 / CRKL)",    "swap"),
    ("ex6_hemopexin_shuffled", "Hemopexin\n(MALIDUP-ns)",   "swap"),
    # Hinge & multi-domain (5..7)
    ("ex4a_narl_rcsb_hinge",   "NarL / RcsB\n(hinge)",      "hinge"),
    ("ex4b_adk_hinge",         "Adenylate\nkinase",         "hinge"),
    ("ex5_bcl11a_fingers",     "BCL11A ZFs\n(20 models)",   "hinge"),
]

COL_BRACKETS = [
    (0, 2, "Circular permutation"),
    (3, 4, "Domain swap & non-seq."),
    (5, 7, "Hinge & multi-domain"),
]

NO_REF = {
    "ex1_lectin_cp": "6-pair ref.",
    "ex4a_narl_rcsb_hinge": "no ref.",
}
COLS_B = [c for c in COLS if c[0] not in NO_REF]
COL_BRACKETS_B = [
    (0, 1, "Circular permutation"),
    (2, 3, "Domain swap & non-seq."),
    (4, 5, "Hinge & multi-domain"),
]
IDENTITY = {"ex4b_adk_hinge", "ex5_bcl11a_fingers"}
HIDDEN = {"usalign_mm3"}

PROG_LABELS = {
    "icarus":       "ICARUS2",
    "tmalign_cp":   "TM-align -cp",
    "kpax_flex":    "KPAX flexible",
    "usalign_mm7":  "US-align -mm 7",
    "fatcat_flex":  "FATCAT flexible",
    "tmalign":      "TM-align",
    "usalign":      "US-align",
    "kpax":         "KPAX",
    "foldseek_tm":  "Foldseek (TM mode)",
    "fatcat_rigid": "FATCAT rigid",
    "foldseek_3di": "Foldseek (3Di+AA)",
    "dali":         "DALI",
    "foldseek_lol": "LoL-align",
    "reseek":       "Reseek",
}


def _num(x):
    try:
        val = float(x)
        return 0.0 if val != val else val
    except (TypeError, ValueError):
        return 0.0


# ---------------------------------------------------------------- Load primary v2.21.0 values
tm_data = {}   # (ex, prog) -> float
ref_data = {}  # (ex, prog) -> float or None
src_map = {}

for ex_id, _, _ in COLS:
    if ex_id == "ex5_bcl11a_fingers":
        p = DATA_ROOT / ex_id / "models_summary.tsv"
        for r in csv.DictReader(open(p), delimiter="\t"):
            pr = r["program"]
            if pr in HIDDEN:
                continue
            tm_data[(ex_id, pr)] = _num(r["tm_mean"])
            ref_data[(ex_id, pr)] = _num(r["on5_mean"])
            src_map[(ex_id, pr)] = (str(p), "tm_mean", "on5_mean")
    else:
        p = DATA_ROOT / ex_id / "scores.tsv"
        for r in csv.DictReader(open(p), delimiter="\t"):
            pr = r["program"]
            if pr in HIDDEN:
                continue
            tm_data[(ex_id, pr)] = _num(r["tm"])
            if ex_id in NO_REF:
                ref_data[(ex_id, pr)] = None
                src_map[(ex_id, pr)] = (str(p), "tm", "")
            else:
                col_b = "ref_on_5A" if ex_id in IDENTITY else "ref_recovered"
                ref_data[(ex_id, pr)] = _num(r[col_b])
                src_map[(ex_id, pr)] = (str(p), "tm", col_b)


def mean_tm(pr):
    return float(np.mean([tm_data[(ex_id, pr)] for ex_id, _, _ in COLS]))


def mean_ref(pr):
    vals = [ref_data[(ex_id, pr)] for ex_id, _, _ in COLS if ex_id not in NO_REF]
    return float(np.mean(vals)) * 100.0


FLEX_PROGS = sorted(["kpax_flex", "usalign_mm7", "fatcat_flex"], key=lambda p: -mean_tm(p))
RIGID_PROGS = sorted(
    ["tmalign", "usalign", "kpax", "foldseek_tm", "fatcat_rigid", "foldseek_3di", "dali", "foldseek_lol", "reseek"],
    key=lambda p: -mean_tm(p),
)

ROW_BANDS = [
    ("ICARUS2",     COBALT,  ["icarus"]),
    ("Permutation", CORAL,   ["tmalign_cp"]),
    ("Flexible",    EMERALD, FLEX_PROGS),
    ("Rigid",       SLATE,   RIGID_PROGS),
]

# Flatten rows with vertical y-positions (clean band gap between the 4 method categories)
ROWS = []
BAND_SPANS = []
y_cur = 0.0
BAND_GAP = 0.36
for b_i, (b_name, b_col, plist) in enumerate(ROW_BANDS):
    y0_b = y_cur
    for pr in plist:
        ROWS.append((pr, b_name, b_col, y_cur))
        y_cur += 1.0
    BAND_SPANS.append((b_name, b_col, y0_b, y_cur))
    if b_i < len(ROW_BANDS) - 1:
        y_cur += BAND_GAP
TOTAL_ROW_UNITS = y_cur

# Column x-positions in mm relative to grid_x0 so Panel a (8 + Mean) and Panel b (6 + Mean)
# share the exact same left edge, dashed Mean divider, Mean column width, and right edge
CELL_W_A = 13.75
CELL_H = 4.08
CAT_GAP_MM = 0.24 * CELL_W_A        # 3.30 mm between challenge categories
MEAN_GAP_MM = 0.46 * CELL_W_A       # 6.325 mm before Mean column
MEAN_W_MM = CELL_W_A                # 13.75 mm Mean column in both panels

COL_X_A = []
x_mm = 0.0
for ci, (ex_id, ex_lab, cat) in enumerate(COLS):
    if ci > 0 and COLS[ci - 1][2] != cat:
        x_mm += CAT_GAP_MM
    COL_X_A.append(x_mm)
    x_mm += CELL_W_A
DATA_W_MM = x_mm                    # 116.60 mm total data-block width
SEP_X_MM = DATA_W_MM + MEAN_GAP_MM / 2.0
MEAN_X_MM = DATA_W_MM + MEAN_GAP_MM
TOTAL_W_MM = MEAN_X_MM + MEAN_W_MM  # 136.675 mm

# Panel b: 6 data columns (3 symmetric pairs of 2) filling exact DATA_W_MM with identical CAT_GAP_MM
CELL_W_B = (DATA_W_MM - 2.0 * CAT_GAP_MM) / len(COLS_B)
COL_X_B = []
x_mm = 0.0
for ci, (ex_id, ex_lab, cat) in enumerate(COLS_B):
    if ci > 0 and COLS_B[ci - 1][2] != cat:
        x_mm += CAT_GAP_MM
    COL_X_B.append(x_mm)
    x_mm += CELL_W_B

# ---------------------------------------------------------------- Build Canvas (180.0 x 178.0 mm <= 184.0 mm)
W, H = 180.0, 178.0
fig = plt.figure(figsize=(W * S.MM, H * S.MM), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")


def text(x, y, s, size=6.0, color=INK, weight="normal", ha="left", va="baseline", style="normal", **kw):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
                   family=SANS, style=style, **kw)


# Top panel title
text(1.5, 1.6, "a", size=8.0, weight="bold", color=INK, va="top")
text(5.3, 1.9, "Alignment quality across eight structural rearrangement and conformational examples (TM-score)",
     size=6.5, weight="bold", color=INK, va="top")


def draw_matrix(y_top, cell_h, mode, pan_letter=None, pan_title=None):
    """Draw one structured matrix heatmap panel (8+Mean for TM-score; 6+Mean for reference recovery)."""
    if pan_letter:
        text(1.5, y_top, pan_letter, size=8.0, weight="bold", color=INK, va="top")
        text(5.3, y_top + 0.3, pan_title, size=6.5, weight="bold", color=INK, va="top")

    cols = COLS if mode == "tm" else COLS_B
    col_x = COL_X_A if mode == "tm" else COL_X_B
    cell_w = CELL_W_A if mode == "tm" else CELL_W_B
    brackets = COL_BRACKETS if mode == "tm" else COL_BRACKETS_B
    mean_hdr = "Mean\n(8 pairs)" if mode == "tm" else "Mean\n(6 pairs)"

    grid_x0 = 40.5
    grid_y0 = y_top + 14.6

    # 3 challenge category brackets + 2-line column headers on both panels
    for (i0, i1, b_txt) in brackets:
        xa = grid_x0 + col_x[i0] + 0.4
        xb = grid_x0 + col_x[i1] + cell_w - 0.4
        yb = grid_y0 - 7.4
        ax.plot([xa, xa, xb, xb], [yb + 1.0, yb, yb, yb + 1.0], color=INK2, lw=0.6)
        text((xa + xb) / 2, yb - 0.85, b_txt, size=5.4, weight="bold", color=INK, ha="center", va="bottom")
    for ci, (ex_id, ex_lab, _) in enumerate(cols):
        xc = grid_x0 + col_x[ci] + cell_w / 2.0
        text(xc, grid_y0 - 1.1, ex_lab, size=5.0, color=INK2, ha="center", va="bottom", linespacing=1.10)
    text(grid_x0 + MEAN_X_MM + MEAN_W_MM / 2.0, grid_y0 - 1.1, mean_hdr, size=5.1, weight="bold",
         color=INK, ha="center", va="bottom", linespacing=1.10)

    # Compute column maxima (for bold outline on best method(s) in each column)
    col_max = {}
    for ci, (ex_id, _, _) in enumerate(cols):
        if mode == "tm":
            col_max[ci] = max(tm_data[(ex_id, pr)] for pr, _, _, _ in ROWS)
        else:
            col_max[ci] = max(ref_data[(ex_id, pr)] * 100.0 for pr, _, _, _ in ROWS)
    mean_max = max((mean_tm(pr) if mode == "tm" else mean_ref(pr)) for pr, _, _, _ in ROWS)

    # Colored left accent strips + neutral dark-ink band group labels
    for b_name, b_col, y0_b, y1_b in BAND_SPANS:
        ya = grid_y0 + y0_b * cell_h + 0.2
        yb = grid_y0 + y1_b * cell_h - 0.2
        ax.add_patch(Rectangle((9.2, ya), 1.45, yb - ya, fc=b_col, ec="none", zorder=2))
        if b_name in ("Flexible", "Rigid"):
            text(7.6, (ya + yb) / 2, b_name, size=5.1, weight="bold", color=INK2,
                 ha="right", va="center", rotation=90)
        elif b_name == "Permutation":
            text(7.6, (ya + yb) / 2, "Perm.", size=5.0, weight="bold", color=INK2,
                 ha="right", va="center")
        if y0_b > 0:
            yd = grid_y0 + (y0_b - BAND_GAP / 2.0) * cell_h
            ax.plot([9.2, grid_x0 + TOTAL_W_MM], [yd, yd], color="#DFE3EA", lw=0.45, zorder=1)

    # Vertical dashed divider before Mean column
    x_sep = grid_x0 + SEP_X_MM
    ax.plot([x_sep, x_sep], [grid_y0 - 0.5, grid_y0 + TOTAL_ROW_UNITS * cell_h + 0.5],
            color="#B5BCC9", lw=0.55, ls="--", zorder=2)

    # Draw cells
    pad = 0.23
    for pr, b_name, b_col, yu in ROWS:
        y0 = grid_y0 + yu * cell_h
        is_ic = (pr == "icarus")
        text(grid_x0 - 1.5, y0 + cell_h / 2 + 0.08, PROG_LABELS[pr], size=5.2,
             weight="bold" if is_ic else "normal",
             color=INK if is_ic else INK2, ha="right", va="center")

        for ci, (ex_id, _, _) in enumerate(cols):
            x0 = grid_x0 + col_x[ci]
            raw_val = tm_data[(ex_id, pr)] if mode == "tm" else ref_data[(ex_id, pr)] * 100.0
            norm_v = np.clip(raw_val if mode == "tm" else raw_val / 100.0, 0.0, 1.0)
            fc_ = CMAP(norm_v)
            tol = 0.005 if mode == "tm" else 0.5
            is_best = raw_val >= col_max[ci] - tol

            ax.add_patch(Rectangle((x0 + pad, y0 + pad), cell_w - 2 * pad, cell_h - 2 * pad,
                                   fc=fc_, ec=INK if is_best else "white",
                                   lw=1.2 if is_best else 0.45, zorder=3 if is_best else 2))
            txt_col = "white" if lum(fc_) < 0.23 else INK
            s_val = f"{raw_val:.2f}" if mode == "tm" else f"{raw_val:.0f}"
            text(x0 + cell_w / 2, y0 + cell_h / 2 + 0.08, s_val, size=5.0,
                 weight="bold" if (is_best or is_ic) else "normal",
                 color=txt_col, ha="center", va="center", zorder=4)

        # Mean column cell
        xm = grid_x0 + MEAN_X_MM
        m_val = mean_tm(pr) if mode == "tm" else mean_ref(pr)
        m_norm = np.clip(m_val if mode == "tm" else m_val / 100.0, 0.0, 1.0)
        fc_m = CMAP(m_norm)
        is_mbest = m_val >= mean_max - (0.005 if mode == "tm" else 0.5)
        ax.add_patch(Rectangle((xm + pad, y0 + pad), MEAN_W_MM - 2 * pad, cell_h - 2 * pad,
                               fc=fc_m, ec=INK if is_mbest else "white",
                               lw=1.2 if is_mbest else 0.45, zorder=3 if is_mbest else 2))
        txt_col = "white" if lum(fc_m) < 0.23 else INK
        s_m = f"{m_val:.2f}" if mode == "tm" else f"{m_val:.0f}"
        text(xm + MEAN_W_MM / 2, y0 + cell_h / 2 + 0.08, s_m, size=5.0,
             weight="bold", color=txt_col, ha="center", va="center", zorder=4)

    return grid_y0 + TOTAL_ROW_UNITS * cell_h


y_end_a = draw_matrix(1.6, CELL_H, mode="tm")

# Subtle divider between Panel a & Panel b
ax.plot([1.5, W - 1.5], [y_end_a + 2.5, y_end_a + 2.5], color="#E5E8EE", lw=0.55)

y_end_b = draw_matrix(
    y_end_a + 4.3, CELL_H, mode="ref",
    pan_letter="b",
    pan_title="Reference residue pairs recovered (%) across six referenced pairs",
)

# Bottom colorbar + explicit key strip
yk = y_end_b + 3.8
cb_x, cb_w, cb_h = 40.5, 52.0, 2.3
grad = np.linspace(0, 1, 256).reshape(1, -1)
ax.imshow(grad, extent=(cb_x, cb_x + cb_w, yk + cb_h, yk), cmap=CMAP, aspect="auto", zorder=2)
ax.add_patch(Rectangle((cb_x, yk), cb_w, cb_h, fc="none", ec=HAIR, lw=0.45, zorder=3))
text(cb_x - 1.5, yk + 1.25, "Score scale", size=5.0, weight="bold", color=INK, ha="right", va="center")
for frac, lbl_ in [(0.0, "0.00 / 0%"), (0.5, "0.50 / 50%"), (1.0, "1.00 / 100%")]:
    text(cb_x + frac * cb_w, yk + cb_h + 2.7, lbl_, size=5.0, color=INK2,
         ha="left" if frac == 0 else ("right" if frac == 1 else "center"))

kx = 108.0
ax.add_patch(Rectangle((kx, yk + 0.05), 3.6, 2.2, fc=CMAP(0.82), ec=INK, lw=1.2, zorder=3))
text(kx + 4.8, yk + 1.3, "Column best (within 0.005 TM / 0.5%)", size=5.0, color=INK, va="center")

# Concise 2-line footnote aligned under full table width (x = 9.2 .. 177.2)
text(9.2, yk + 7.2,
     "Panel b: curated reference pairs for Saposins, DNA MTases, SH3–SH2, and Hemopexin; self-paired residues within 5 Å for Adenylate kinase and BCL11A (mean over 20 NMR models).\n"
     "Lectins (6-pair reference) and NarL / RcsB (no curated reference) are evaluated by TM-score in panel a only.",
     size=5.0, color=INK2, va="top", linespacing=1.28)

# Write full-precision values TSV (preserving exact schema + mean rows)
OUT_ROWS = []
for ex_id, _, _ in COLS:
    for pr, _, _, _ in ROWS:
        src_p, col_a, col_b = src_map[(ex_id, pr)]
        OUT_ROWS.append(("a", f"{ex_id} | {PROG_LABELS[pr]} | TM-score", f"{tm_data[(ex_id, pr)]:.4f}",
                         "", "", src_p, f"program={pr} column {col_a}"))
        if ref_data[(ex_id, pr)] is not None:
            OUT_ROWS.append(("b", f"{ex_id} | {PROG_LABELS[pr]} | ref_pct", f"{ref_data[(ex_id, pr)] * 100:.2f}",
                             "", "", src_p, f"program={pr} column {col_b}"))
for pr, _, _, _ in ROWS:
    OUT_ROWS.append(("a", f"mean_8_pairs | {PROG_LABELS[pr]} | TM-score", f"{mean_tm(pr):.4f}", "", "",
                     str(DATA_ROOT / "overview_values.tsv"), "mean TM-score across 8 examples"))
    OUT_ROWS.append(("b", f"mean_6_pairs | {PROG_LABELS[pr]} | ref_pct", f"{mean_ref(pr):.2f}", "", "",
                     str(DATA_ROOT / "overview_values.tsv"), "mean ref recovery (%) across 6 referenced examples"))

C.write_values("ed2_examples", OUT_ROWS)
fig.savefig(ED_OUT / "ed2_examples.pdf", dpi=600)
fig.savefig(ED_OUT / "ed2_examples.png", dpi=600)
fig.savefig(ED_OUT / "ed2_examples_preview.png", dpi=200)
print(f"Saved ED Fig. 2 (ed/ed2_examples.png/pdf) with {len(OUT_ROWS)} rows")
