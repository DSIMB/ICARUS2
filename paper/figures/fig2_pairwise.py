#!/usr/bin/env python3
"""Figure 2 for ICARUS2 (v2.21.0): Pairwise Alignment Benchmarks.

Panels:
  a  Classical pairwise alignments across four sequential / non-trivial benchmarks
     (HOMSTRAD control n = 135, MALIDUP n = 241, MALISAM n = 130, SISYPHUS n = 108),
     paired with an explicit methods legend card on the right.
  b  Conformational changes and non-sequential rearrangements across nine benchmarks
     (Conformations, MALIDUP 25° & 45° hinges, BAliBASE 8, HOMSTRAD-cp, CP-seq,
     MALIDUP-ns, MALISAM-ns, RIPC). Zero "+X pp" badges, colon-free titles.
  c  Circular permutation (Concanavalin A vs Pea Lectin) and hinge-domain closure
     (Adenylate kinase 4AKE vs 1AKE), with white-background blue-contour ICARUS2 cards.

Outputs: paper/figures/out/fig2.{png,pdf}, fig2_preview.png, fig2_values.tsv.
"""
import csv
import os
from fractions import Fraction

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path
import numpy as np
from PIL import Image

import nmstyle as S
import v221common as C

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = S.ROOT
OUT = S.OUT
SRC = os.path.join(ROOT, "data", "v221_rerun", "two_structures", "values_v221.tsv")
SRC_HOM = os.path.join(ROOT, "data", "v221_rerun", "two_structures", "homstrad_ctrl_values_v221.tsv")
EXS = os.path.join(ROOT, "data", "paper_2100", "examples", "all_scores_2100.tsv")
BUILD = C.asset_dir("fig2_build")
P21 = os.path.join(ROOT, "data", "paper_2100", "examples")
R26 = os.path.join(ROOT, "data", "report_2026-10", "examples")

# ---------------------------------------------------------------- Palette & fonts (strict neutral text)
INK = "#1a1a1a"
INK2 = "#46453f"
MUTED = "#767b86"
HAIR = "#D6D9E0"
CARD_BG = "#F6F7F9"
CARD_EDGE = "#DFE3EA"

COBALT = "#1D5FB8"       # ICARUS2 signature cobalt blue
NAVY = "#133F7B"
ORANGE = "#E8602C"       # TM-align -cp / C-half / LID
TEAL = "#1F9485"         # KPAX flexible
PURPLE = "#7E6FA8"       # FATCAT flexible
BROWN = "#8C564B"        # KPAX (rigid)
COOL_GREY = "#8E96A4"    # TM-align
AMBER = "#D99526"        # LoL-align (distinct colorblind-safe gold)
LIGHT_GREY = "#C7C4BC"   # Foldseek (3Di+AA)
MISS_BG = "#F8DFDF"
MISS_FG = "#C84B4B"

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

# All 14 programs in values_v221.tsv / homstrad_ctrl_values_v221.tsv
TWO = [
    ("ICARUS2", "ICARUS", None),
    ("TM-align", "TM-align", None),
    ("TM-align -cp",
     {"standard": "TM-align -cp", "standard_ctrl": "TM-align -cp", "capability": "TM-align -cp superposition"},
     {"standard": "TM-align -cp native pairs", "standard_ctrl": "TM-align -cp native pairs", "capability": "TM-align -cp"}),
    ("US-align", "US-align", None),
    ("US-align -mm 7", "US-align -mm 7", "US-align -mm 7 native pairs"),
    ("KPAX", "KPAX", None),
    ("KPAX flexible", "KPAX flexible", None),
    ("FATCAT rigid", "FATCAT rigid", None),
    ("FATCAT flexible", "FATCAT flexible", None),
    ("Foldseek", "Foldseek (3Di+AA)", "Foldseek (3Di+AA) native pairs"),
    ("Foldseek (TM mode)", "Foldseek (TM-align mode)", "Foldseek (TM-align mode) native pairs"),
    ("LoL-align", "LoL-align", "LoL-align native pairs"),
    ("DALI", "DALI", "DALI native pairs"),
    ("Reseek", "Reseek", "Reseek native pairs"),
]

# Eight featured vertical-bar methods (always in fixed order; ICARUS2 first)
FEATURED = [
    ("ICARUS2", COBALT),
    ("TM-align -cp", ORANGE),
    ("KPAX flexible", TEAL),
    ("FATCAT flexible", PURPLE),
    ("KPAX", BROWN),
    ("TM-align", COOL_GREY),
    ("LoL-align", AMBER),
    ("Foldseek", LIGHT_GREY),
]

v = {}
for r in csv.DictReader(open(SRC), delimiter="\t"):
    v[(r["group"], r["set"], r["program"])] = r
for r in csv.DictReader(open(SRC_HOM), delimiter="\t"):
    v[(r["group"], r["set"], r["program"])] = r


def _num(x):
    return Fraction(x) if x not in ("", "NA", None) else Fraction(0)


def precise(group, key, prog_row):
    r = v.get((group, key, prog_row))
    if r is None:
        return None
    if "exact_mean" in r and r["exact_mean"]:
        return float(r["exact_mean"]), r["source"], f"mean of ref_agreement x 100 over {r['n']} HOMSTRAD families"
    if ";" in r["source"]:
        return None
    col = "native_ref_agreement" if r["scoring"] == "own pairs" else "ref_agreement"
    rows = list(csv.DictReader(open(r["source"]), delimiter="\t"))
    if col not in rows[0]:
        return None
    if group == "standard" and key == "RIPC":
        rows = [x for x in rows if x["ref_pairs"] not in ("", "0", "NA")]
        m = sum(_num(x[col]) for x in rows) / len(rows)
        rule = f"mean of {col} x 100 over {len(rows)} pairs with ref_pairs > 0"
    elif group == "standard":
        m = sum(_num(x[col]) for x in rows) / len(rows)
        rule = f"mean of {col} x 100 over all {len(rows)} pairs (NA = 0)"
    elif key == "BAliBASE 8":
        fam = {}
        for x in rows:
            fam.setdefault(x["query"][:4], []).append(_num(x[col]))
        m = sum(sum(a) / len(a) for a in fam.values()) / len(fam)
        rule = f"mean over 5 families of family mean of {col} x 100; {len(rows)} pairs"
    else:
        return None
    m = float(m * 100)
    if abs(m - float(r["mean_pct"])) > 0.005 + 1e-9:
        raise SystemExit(f"precise mean {m:.6f} disagrees with {r['mean_pct']} for {key}/{prog_row}")
    return m, r["source"], rule


def get_set_data(group, key):
    out = {}
    src_default = SRC_HOM if group == "standard_ctrl" else SRC
    for name, row, own in TWO:
        rk = row[group] if isinstance(row, dict) else row
        r = v.get((group, key, rk))
        if r is None:
            continue
        p = precise(group, key, rk)
        mean_val = p[0] if p is not None else float(r["mean_pct"])
        out[name] = dict(
            mean=mean_val,
            low=float(r["low"]) if r["low"] else mean_val,
            high=float(r["high"]) if r["high"] else mean_val,
            n=r["n"],
            unit=r["unit"],
            src=p[1] if p is not None else src_default,
            rule=p[2] if p is not None else "table value (2 decimals)",
        )
    return out


# ---------------------------------------------------------------- Canvas setup (180.0 x 184.0 mm)
W, H = 180.0, 184.0
fig = plt.figure(figsize=(W * S.MM, H * S.MM), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")

OUT_ROWS = []


def text(x, y, s, size=6.0, color=INK, weight="normal", ha="left", va="baseline", style="normal", **kw):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
                   family=SANS, style=style, **kw)


def panel_title(x, y, let, title):
    text(x, y, let, size=8.0, weight="bold", color=INK, va="top")
    text(x + 3.8, y + 0.3, title, size=6.7, weight="bold", color=INK, va="top")


def rbox(x, y, w, h, fc="white", ec=HAIR, lw=0.5, r=1.4, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def ribbon_band(x0a, x0b, y0, x1a, x1b, y1, color, alpha=0.28, z=2):
    ym = (y0 + y1) / 2
    verts = [(x0a, y0), (x0a, ym), (x1a, ym), (x1a, y1),
             (x1b, y1), (x1b, ym), (x0b, ym), (x0b, y0), (x0a, y0)]
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
             Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), fc=color, ec="none", alpha=alpha, zorder=z))


# ---------------------------------------------------------------- Grouped Vertical Bar Helper (zero gridlines, zero coloured text)
def draw_bar_panel(ax_p, sets_spec, pan_id, dividers=None):
    """Draw a clean vertical grouped bar chart across benchmark groups (zero +pp pills, zero gridlines)."""
    n_sets = len(sets_spec)
    n_m = len(FEATURED)
    bar_w = 0.092
    gap_in = 0.011
    step = bar_w + gap_in
    cluster_w = n_m * bar_w + (n_m - 1) * gap_in
    offsets = np.array([(i - (n_m - 1) / 2.0) * step for i in range(n_m)])

    xs_centers = np.arange(n_sets, dtype=float)
    ylim_top = 111.5

    for gi, (label_top, label_sub, grp, key) in enumerate(sets_spec):
        data = get_set_data(grp, key)
        ic_d = data["ICARUS2"]
        others_all = [d["mean"] for k_, d in data.items() if k_ != "ICARUS2"]
        med_other = float(np.median(others_all))
        best_other_name, best_other_d = max(((k_, d) for k_, d in data.items() if k_ != "ICARUS2"),
                                            key=lambda kv: kv[1]["mean"])
        lead = ic_d["mean"] - best_other_d["mean"]
        src_tbl = SRC_HOM if grp == "standard_ctrl" else SRC

        for mname, _ in FEATURED:
            dm = data[mname]
            OUT_ROWS.append((pan_id, f"{key} | {mname}", f"{dm['mean']:.4f}", f"{dm['low']:.2f}",
                             f"{dm['high']:.2f}", dm["src"], dm["rule"]))
        OUT_ROWS.append((pan_id, f"{key} | median of 13 other methods", f"{med_other:.4f}", "", "", src_tbl,
                         "median mean_pct across 13 competing methods"))
        OUT_ROWS.append((pan_id, f"{key} | ICARUS2 lead vs best rival ({best_other_name})", f"{lead:+.4f}",
                         "", "", src_tbl, "full-precision difference vs highest competing method"))

        cx = xs_centers[gi]
        ax_p.axvspan(cx - cluster_w / 2 - 0.035, cx + cluster_w / 2 + 0.035, ymin=0, ymax=100.0 / ylim_top,
                     color="#F9FAFC", zorder=0.2)

        for mi, (mname, col) in enumerate(FEATURED):
            dm = data[mname]
            bx = cx + offsets[mi]
            val = dm["mean"]
            lo_err = max(0.0, val - dm["low"])
            hi_err = max(0.0, dm["high"] - val)
            ec_ = NAVY if mi == 0 else "none"
            lw_ = 0.45 if mi == 0 else 0.0
            ax_p.bar(bx, val, width=bar_w, color=col, edgecolor=ec_, linewidth=lw_, zorder=3)
            w_col = INK if mi == 0 else "#4F535C"
            ax_p.plot([bx, bx], [val - lo_err, val + hi_err], color=w_col, lw=0.60 if mi == 0 else 0.44, zorder=4)
            cap = bar_w * 0.28
            ax_p.plot([bx - cap, bx + cap], [val + hi_err, val + hi_err], color=w_col, lw=0.52 if mi == 0 else 0.38, zorder=4)
            ax_p.plot([bx - cap, bx + cap], [val - lo_err, val - lo_err], color=w_col, lw=0.52 if mi == 0 else 0.38, zorder=4)

        # Functional reference line: horizontal dashed dark marker for median of all 13 competing methods
        ax_p.plot([cx - cluster_w / 2 - 0.015, cx + cluster_w / 2 + 0.015], [med_other, med_other],
                  color="#2D313A", lw=0.90, ls=(0, (2.2, 1.4)), zorder=5)

        # Direct % labels above ICARUS2 (bar 0, bold dark ink) and highest shown competing bar (dark grey ink)
        best_mi = max(range(1, len(FEATURED)), key=lambda i: data[FEATURED[i][0]]["mean"])
        best_shown_name, _ = FEATURED[best_mi]
        best_shown_d = data[best_shown_name]
        ic_top = ic_d["high"]
        rv_top = best_shown_d["high"]
        bx_ic = cx + offsets[0]
        bx_rv = cx + offsets[best_mi]

        ic_y = ic_top + 1.8
        rv_y = rv_top + 1.8
        if best_mi == 1 and abs(ic_y - rv_y) < 5.5:
            ax_p.text(bx_ic - 0.02, ic_y, f"{ic_d['mean']:.1f}", ha="right", va="bottom",
                      fontsize=5.1, fontweight="bold", color=INK, zorder=6)
            ax_p.text(bx_rv + 0.02, rv_y, f"{best_shown_d['mean']:.1f}", ha="left", va="bottom",
                      fontsize=5.0, fontweight="normal", color=INK2, zorder=6)
        elif best_mi == 1 and ic_d["high"] >= rv_y - 2.0:
            ax_p.text(bx_ic, ic_y, f"{ic_d['mean']:.1f}", ha="center", va="bottom",
                      fontsize=5.1, fontweight="bold", color=INK, zorder=6)
            ax_p.text(bx_rv - bar_w * 0.18, rv_y, f"{best_shown_d['mean']:.1f}", ha="left", va="bottom",
                      fontsize=5.0, fontweight="normal", color=INK2, zorder=6)
        elif best_mi == 2 and abs(ic_y - rv_y) < 8.0 and n_sets >= 8:
            ax_p.text(bx_ic - 0.04, ic_y, f"{ic_d['mean']:.1f}", ha="center", va="bottom",
                      fontsize=5.1, fontweight="bold", color=INK, zorder=6)
            ax_p.text(bx_rv + 0.06, rv_y, f"{best_shown_d['mean']:.1f}", ha="center", va="bottom",
                      fontsize=5.0, fontweight="normal", color=INK2, zorder=6)
        else:
            ax_p.text(bx_ic, ic_y, f"{ic_d['mean']:.1f}", ha="center", va="bottom",
                      fontsize=5.1, fontweight="bold", color=INK, zorder=6)
            ax_p.text(bx_rv, rv_y, f"{best_shown_d['mean']:.1f}", ha="center", va="bottom",
                      fontsize=5.0, fontweight="normal", color=INK2, zorder=6)

    if dividers:
        for d_idx in dividers:
            ax_p.axvline(d_idx + 0.5, color="#C6CBD4", lw=0.55, ls="--", ymin=0.0, ymax=0.94, zorder=1)

    ax_p.set_xlim(-0.55, n_sets - 0.45)
    ax_p.set_ylim(0, ylim_top)
    ax_p.spines["left"].set_bounds(0, 100)
    ax_p.set_yticks([0, 20, 40, 60, 80, 100])
    ax_p.set_yticklabels(["0", "20", "40", "60", "80", "100"], fontsize=5.4, color=INK2)
    ax_p.set_ylabel("Reference pairs recovered (%)", fontsize=5.8, color=INK, labelpad=2.8)
    ax_p.set_xticks(xs_centers)
    ax_p.set_xticklabels([f"{t}\n{s}" for t, s, _, _ in sets_spec], fontsize=5.1 if n_sets >= 8 else 5.3,
                         color=INK, linespacing=1.15)
    ax_p.tick_params(axis="x", length=0, pad=2.5)
    ax_p.tick_params(axis="y", length=2.2, width=0.55, color=INK2, pad=2.0)
    ax_p.spines["top"].set_visible(False)
    ax_p.spines["right"].set_visible(False)
    ax_p.spines["left"].set_color(INK2)
    ax_p.spines["left"].set_linewidth(0.55)
    ax_p.spines["bottom"].set_color(INK2)
    ax_p.spines["bottom"].set_linewidth(0.55)


# ================================================================ PANEL A: Classical pairwise alignments + Legend card
ya_top = 1.4
panel_title(1.5, ya_top, "a", "Classical pairwise alignments")

sets_a = [
    ("HOMSTRAD", "(sequential, n = 135)", "standard_ctrl", "HOMSTRAD"),
    ("MALIDUP", "(sequential, n = 241)", "standard", "MALIDUP"),
    ("MALISAM", "(sequential, n = 130)", "standard", "MALISAM"),
    ("SISYPHUS", "(non-trivial, n = 108)", "standard", "SISYPHUS"),
]

ax_a = S.axes_mm(fig, 11.5, ya_top + 5.6, 104.0, 36.2, W, H)
draw_bar_panel(ax_a, sets_a, "a")

# Clean explicit 2-column Legend & Benchmark Key card right beside Panel a (x = 119.5 .. 178.5)
lx0, ly0, lw, lh = 119.5, ya_top + 6.4, 59.0, 36.2
rbox(lx0, ly0, lw, lh, fc=CARD_BG, ec=CARD_EDGE, lw=0.55, r=1.6, z=0)
text(lx0 + 2.6, ly0 + 3.8, "Methods shown (panels a, b)", size=5.5, weight="bold", color=INK)
ax.plot([lx0 + 2.4, lx0 + lw - 2.4], [ly0 + 5.3, ly0 + 5.3], color=HAIR, lw=0.45)

col_x = [lx0 + 2.6, lx0 + 30.8]
for idx_m, (mname, col) in enumerate(FEATURED):
    c_idx = idx_m // 4
    r_idx = idx_m % 4
    xx = col_x[c_idx]
    yy = ly0 + 8.7 + r_idx * 4.35
    ax.add_patch(Rectangle((xx, yy - 1.5), 3.8, 2.0, fc=col,
                           ec=NAVY if idx_m == 0 else "none", lw=0.45, zorder=2))
    text(xx + 4.8, yy, mname, size=5.2,
         weight="bold" if idx_m == 0 else "normal",
         color=INK)

ax.plot([lx0 + 2.4, lx0 + lw - 2.4], [ly0 + 25.4, ly0 + 25.4], color=HAIR, lw=0.45)

# Whisker & median indicators
yy_w = ly0 + 29.4
ax.plot([lx0 + 4.5, lx0 + 4.5], [yy_w - 1.8, yy_w + 0.5], color=INK, lw=0.7)
ax.plot([lx0 + 3.3, lx0 + 5.7], [yy_w - 1.8, yy_w - 1.8], color=INK, lw=0.6)
ax.plot([lx0 + 3.3, lx0 + 5.7], [yy_w + 0.5, yy_w + 0.5], color=INK, lw=0.6)
text(lx0 + 7.6, yy_w - 0.25, "95% bootstrap CI (2,000 resamples)", size=5.0, color=INK2)

yy_m = ly0 + 33.4
ax.plot([lx0 + 2.6, lx0 + 6.4], [yy_m - 0.6, yy_m - 0.6], color="#2D313A", lw=1.0, ls=(0, (2.2, 1.4)))
text(lx0 + 7.6, yy_m - 0.1, "Median of 13 competing tools", size=5.0, color=INK2)

# ================================================================ PANEL B: Conformational changes & non-sequential rearrangements
yb_top = 53.0
panel_title(1.5, yb_top, "b", "Conformational changes and non-sequential rearrangements")

sets_b = [
    ("Conformations", "(2 states, n = 168)", "capability", "Conformations"),
    ("MALIDUP 25°", "(hinge, n = 235)", "standard", "MALIDUP hinge 25"),
    ("MALIDUP 45°", "(hinge, n = 235)", "standard", "MALIDUP hinge 45"),
    ("BAliBASE 8", "(swapped, n = 400)", "capability", "BAliBASE 8"),
    ("HOMSTRAD-cp", "(built CP, n = 135)", "capability", "HOMSTRAD-cp"),
    ("CP-seq", "(natural CP, n = 320)", "capability", "CP-seq"),
    ("MALIDUP-ns", "(non-seq., n = 241)", "standard", "MALIDUP-ns"),
    ("MALISAM-ns", "(non-seq., n = 130)", "standard", "MALISAM-ns"),
    ("RIPC", "(hard pairs, n = 23)", "standard", "RIPC"),
]

ax_b = S.axes_mm(fig, 11.5, yb_top + 5.6, 166.5, 37.2, W, H)
draw_bar_panel(ax_b, sets_b, "b", dividers=[2, 5])

# Subtle divider above Panel c
ax.plot([1.5, W - 1.5], [104.6, 104.6], color="#E7E9EE", lw=0.5)

# ================================================================ PANEL C: Two unmistakable structural vignettes
yc0 = 106.2
panel_title(1.5, yc0, "c", "Circular permutation and hinge-domain closure")

ex_tbl = {(r["example"], r["program"]): r for r in csv.DictReader(open(EXS), delimiter="\t")}

vw, vgap = 87.6, 1.8
vy = yc0 + 4.8
vh = 67.2


def autocrop_box(path, pad=8):
    a = np.array(Image.open(path).convert("RGBA"))
    ys, xs = np.where(a[:, :, 3] > 8)
    return (max(int(xs.min()) - pad, 0), max(int(ys.min()) - pad, 0),
            min(int(xs.max()) + pad, a.shape[1]), min(int(ys.max()) + pad, a.shape[0]))


def place_struct(path, x, y, w, h, bb, sc_):
    im = Image.open(path).convert("RGBA").crop(bb)
    iw, ih = im.size
    nw, nh = iw * sc_, ih * sc_
    x0, y0 = x + (w - nw) / 2, y + (h - nh) / 2
    ax.imshow(np.asarray(im), extent=(x0, x0 + nw, y0 + nh, y0), zorder=2, interpolation="lanczos")
    return lambda px_, py_: np.array([x0 + (px_ - bb[0]) * sc_, y0 + (py_ - bb[1]) * sc_])


# ---------- LEFT CARD: Circular permutation (Concanavalin A vs Pea Lectin) ----------
xl = 1.5
rbox(xl, vy, vw, vh, fc=CARD_BG, ec=CARD_EDGE, lw=0.55, r=1.8, z=0)
text(xl + 2.6, vy + 3.8, "Circular permutation", size=6.4, weight="bold", color=INK)
text(xl + 2.6, vy + 6.9, "Concanavalin A (fixed) vs Pea Lectin (RIPC)", size=5.2, color=INK2)

exk_l = "ex1_lectin_cp"
tm_l_rig = float(ex_tbl[(exk_l, "tmalign")]["tm"])
tm_l_ica = float(ex_tbl[(exk_l, "icarus")]["tm"])

OUT_ROWS.append(("c", "lectin_cp | TM-align", f"{tm_l_rig:.4f}", "", "", EXS, "ex1_lectin_cp tmalign"))
OUT_ROWS.append(("c", "lectin_cp | ICARUS2", f"{tm_l_ica:.4f}", "", "", EXS, "ex1_lectin_cp icarus"))

boxes_l = {o: autocrop_box(os.path.join(BUILD, f"lectin_cp_{o}.png")) for o in ("rigid", "icarus")}
bw_l, bh_l = (vw - 5.4) / 2, 31.0
sc_l = min(min(bw_l / (b[2] - b[0]), bh_l / (b[3] - b[1])) for b in boxes_l.values())

for j, (o, lab_, tm_, n_aln_, is_ic) in enumerate([
    ("rigid", "TM-align (sequential)", tm_l_rig, 115, False),
    ("icarus", "ICARUS2 (permuted)", tm_l_ica, 213, True),
]):
    cx0 = xl + 1.8 + j * (bw_l + 1.8)
    rbox(cx0, vy + 8.8, bw_l, vh - 10.6, fc="white",
         ec=COBALT if is_ic else "#E2E5EC", lw=0.85 if is_ic else 0.45, r=1.3, z=0.5)
    text(cx0 + bw_l / 2, vy + 12.0, lab_, size=5.6, weight="bold", color=INK, ha="center")
    place_struct(os.path.join(BUILD, f"lectin_cp_{o}.png"), cx0 + 0.8, vy + 12.6, bw_l - 1.6, bh_l - 3.4, boxes_l[o], sc_l)

    dx0, dx1 = cx0 + 8.2, cx0 + bw_l - 2.0
    dw_ = dx1 - dx0
    y_cona = vy + 42.2
    y_pea = vy + 52.8
    bh_1d = 3.2

    text(dx0 - 1.0, y_cona + 2.2, "ConA", size=5.0, color=INK2, weight="bold", ha="right")
    text(dx0 - 1.0, y_pea + 2.2, "Pea", size=5.0, color=INK2, weight="bold", ha="right")

    ca_n0, ca_n1 = dx0, dx0 + 0.48 * dw_
    ca_c0, ca_c1 = dx0 + 0.52 * dw_, dx1
    pe_n0, pe_n1 = dx0, dx0 + 0.46 * dw_
    pe_c0, pe_c1 = dx0 + 0.50 * dw_, dx1

    ax.add_patch(Rectangle((ca_n0, y_cona), ca_n1 - ca_n0, bh_1d, fc="#D1D0CC", ec="#A8A6A0", lw=0.35, zorder=3))
    ax.add_patch(Rectangle((ca_c0, y_cona), ca_c1 - ca_c0, bh_1d, fc="#D1D0CC", ec="#A8A6A0", lw=0.35, zorder=3))
    text((ca_n0 + ca_n1) / 2, y_cona + bh_1d / 2 + 0.05, "1-116", size=5.0, color=INK, ha="center", va="center", zorder=4)
    text((ca_c0 + ca_c1) / 2, y_cona + bh_1d / 2 + 0.05, "123-232", size=5.0, color=INK, ha="center", va="center", zorder=4)

    ribbon_band(ca_n0, ca_n1, y_cona + bh_1d, pe_c0, pe_c1, y_pea, ORANGE, alpha=0.34, z=2)
    ax.add_patch(Rectangle((pe_c0, y_pea), pe_c1 - pe_c0, bh_1d, fc=ORANGE, ec="none", zorder=3))
    text((pe_c0 + pe_c1) / 2, y_pea + bh_1d / 2 + 0.05, "104-234", size=5.0, color="white", weight="bold", ha="center", va="center", zorder=4)

    if is_ic:
        ribbon_band(ca_c0, ca_c1, y_cona + bh_1d, pe_n0, pe_n1, y_pea, COBALT, alpha=0.34, z=2)
        ax.add_patch(Rectangle((pe_n0, y_pea), pe_n1 - pe_n0, bh_1d, fc=COBALT, ec="none", zorder=3))
        text((pe_n0 + pe_n1) / 2, y_pea + bh_1d / 2 + 0.05, "1-103", size=5.0, color="white", weight="bold", ha="center", va="center", zorder=4)
    else:
        ax.add_patch(Rectangle((pe_n0, y_pea), pe_n1 - pe_n0, bh_1d, fc=MISS_BG, ec=MISS_FG, lw=0.45, ls="--", zorder=3))
        text((pe_n0 + pe_n1) / 2, y_pea + bh_1d / 2 + 0.05, "unaligned", size=5.0, color=INK, weight="bold", ha="center", va="center", zorder=4)
        text((ca_c0 + ca_c1) / 2, (y_cona + bh_1d + y_pea) / 2 + 0.1, "× order\nreversed", size=5.0,
             color=INK2, weight="bold", ha="center", va="center", linespacing=1.08, zorder=4)

    text(cx0 + bw_l / 2, vy + vh - 6.2, f"TM-score {tm_:.2f}", size=6.2, weight="bold",
         color=INK, ha="center")
    text(cx0 + bw_l / 2, vy + vh - 3.0, f"{n_aln_}/228 residues aligned (≤ 5 Å)", size=5.0,
         weight="bold" if is_ic else "normal", color=INK if is_ic else INK2, ha="center")


# ---------- RIGHT CARD: Hinge motion (Adenylate kinase 4AKE vs 1AKE) ----------
xr = 1.5 + vw + vgap
rbox(xr, vy, vw, vh, fc=CARD_BG, ec=CARD_EDGE, lw=0.55, r=1.8, z=0)
text(xr + 2.6, vy + 3.8, "Hinge motion", size=6.4, weight="bold", color=INK)
text(xr + 2.6, vy + 6.9, "Adenylate kinase, open (4AKE) vs closed (1AKE)", size=5.2, color=INK2)

exk_r = "ex4b_adk_hinge"
tm_r_rig = float(ex_tbl[(exk_r, "tmalign")]["tm"])
tm_r_ica = float(ex_tbl[(exk_r, "icarus")]["tm"])

OUT_ROWS.append(("c", "adk_hinge | TM-align", f"{tm_r_rig:.4f}", "", "", EXS, "ex4b_adk_hinge tmalign"))
OUT_ROWS.append(("c", "adk_hinge | ICARUS2", f"{tm_r_ica:.4f}", "", "", EXS, "ex4b_adk_hinge icarus"))

boxes_r = {o: autocrop_box(os.path.join(BUILD, f"adk_hinge_{o}.png")) for o in ("rigid", "icarus")}
bw_r, bh_r = (vw - 5.4) / 2, 28.8
sc_r = min(min(bw_r / (b[2] - b[0]), bh_r / (b[3] - b[1])) for b in boxes_r.values())

mk_r = {}
for line in open(os.path.join(BUILD, "adk_hinge_markers.tsv")).read().splitlines()[1:]:
    f = line.split("\t")
    mk_r[f[0]] = (float(f[1]), float(f[2]), f[5], f[6], float(f[7]))

for j, (o, lab_, tm_, is_ic) in enumerate([
    ("rigid", f"TM-align  (TM {tm_r_rig:.2f})", tm_r_rig, False),
    ("icarus", f"ICARUS2  (TM {tm_r_ica:.2f})", tm_r_ica, True),
]):
    cx0 = xr + 1.8 + j * (bw_r + 1.8)
    rbox(cx0, vy + 8.8, bw_r, 32.6, fc="white",
         ec=COBALT if is_ic else "#E2E5EC", lw=0.85 if is_ic else 0.45, r=1.3, z=0.5)
    text(cx0 + bw_r / 2, vy + 11.8, lab_, size=5.6, weight="bold", color=INK, ha="center")
    to_mm = place_struct(os.path.join(BUILD, f"adk_hinge_{o}.png"), cx0 + 0.8, vy + 12.3, bw_r - 1.6, bh_r - 1.0, boxes_r[o], sc_r)

    if not is_ic:
        p0, p1 = to_mm(*mk_r["rigid"][:2]), to_mm(*mk_r["fixed"][:2])
        ax.annotate("", xy=p1, xytext=p0,
                    arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=0.65, mutation_scale=4.2, shrinkA=0, shrinkB=0),
                    zorder=6)
        for q in (p0, p1):
            ax.add_patch(Circle(q, 0.48, fc="white", ec=INK, lw=0.5, zorder=7))
        m_ = (p0 + p1) / 2
        text(m_[0] + 1.5, m_[1] - 3.3, f"{mk_r['rigid'][4]:.0f} Å", size=5.8, weight="bold", color=INK,
             ha="center", va="center", zorder=7, bbox=dict(fc="white", ec="none", pad=0.35, alpha=0.88))
        OUT_ROWS.append(("c", "adk_hinge | LID centroid offset TM-align (A)", f"{mk_r['rigid'][4]:.2f}", "", "",
                         os.path.join(BUILD, "adk_hinge_markers.tsv"), "rigid marker"))
    else:
        q = to_mm(*mk_r["icarus"][:2])
        text(min(max(q[0] + 5.0, cx0 + 13.0), cx0 + bw_r - 11.5), vy + 15.4,
             f"LID within {mk_r['icarus'][4]:.1f} Å", size=5.2, weight="bold", color=INK,
             ha="center", zorder=7, bbox=dict(fc="white", ec="none", pad=0.35, alpha=0.9))
        OUT_ROWS.append(("c", "adk_hinge | LID centroid offset ICARUS2 (A)", f"{mk_r['icarus'][4]:.2f}", "", "",
                         os.path.join(BUILD, "adk_hinge_markers.tsv"), "icarus marker"))


# --- Bottom of Right Card: Exact Per-Residue Cα Distance Profile (1..214) ---
def read_ca_dict(path):
    d = {}
    for line in open(path):
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            d[int(line[22:26])] = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return d


tgt_adk = read_ca_dict(os.path.join(P21, "adk_hinge", "inputs", "AdK_4AKE_A.pdb"))
mov_raw_adk = read_ca_dict(os.path.join(P21, "adk_hinge", "inputs", "AdK_1AKE_A.pdb"))
mov_ic_adk = read_ca_dict(os.path.join(P21, "adk_hinge", "runs", "icarus", "moved.pdb"))
mat_rows = [list(map(float, l.split()[1:])) for l in open(os.path.join(R26, "ex4b_adk_hinge", "runs", "tmalign", "matrix.txt"))
            if len(l.split()) == 5 and l.split()[0] in "012"]
mat = np.array(mat_rows)
t_m, U_m = mat[:, 0], mat[:, 1:]
Ui_m, ti_m = U_m.T, -U_m.T @ t_m
res_adk = sorted(tgt_adk.keys())
d_rig_adk = np.array([np.linalg.norm((Ui_m @ mov_raw_adk[r] + ti_m) - tgt_adk[r]) for r in res_adk])
d_ic_adk = np.array([np.linalg.norm(mov_ic_adk[r] - tgt_adk[r]) for r in res_adk])

leg_py = vy + 44.2
ax.plot([xr + 9.5, xr + 13.5], [leg_py - 0.5, leg_py - 0.5], color=MISS_FG, lw=1.0)
text(xr + 14.3, leg_py, "TM-align (148/214 ≤ 5 Å)", size=5.0, color=INK)
ax.plot([xr + 49.8, xr + 53.8], [leg_py - 0.5, leg_py - 0.5], color=COBALT, lw=1.15)
text(xr + 54.6, leg_py, "ICARUS2 (214/214 ≤ 5 Å)", size=5.0, color=INK, weight="bold")

ax_prof = S.axes_mm(fig, xr + 10.2, vy + 46.5, vw - 12.6, 14.5, W, H)
ax_prof.set_facecolor("white")
# Functional threshold line only (no background gridlines)
ax_prof.axhline(5.0, color=MUTED, lw=0.55, ls="--", zorder=1)
ax_prof.text(211, 5.8, "5 Å", fontsize=5.0, color=MUTED, ha="right", va="bottom")

for (s_, e_, yb_, lab_) in [(32, 67, 21.8, "NMP"), (117, 164, 26.8, "LID")]:
    ax_prof.plot([s_, s_, e_, e_], [yb_ - 1.3, yb_, yb_, yb_ - 1.3], color="#636873", lw=0.55, zorder=2)
    ax_prof.text((s_ + e_) / 2, yb_ + 0.8, lab_, fontsize=5.0, color=INK2, fontweight="bold",
                 ha="center", va="bottom", zorder=4)

ax_prof.fill_between(res_adk, 0, d_rig_adk, color=MISS_FG, alpha=0.10, zorder=2)
ax_prof.plot(res_adk, d_rig_adk, color=MISS_FG, lw=0.85, zorder=3)
ax_prof.plot(res_adk, d_ic_adk, color=COBALT, lw=1.05, zorder=4)
ax_prof.set_xlim(1, 214)
ax_prof.set_ylim(0, 33.5)
ax_prof.set_yticks([0, 10, 20, 30])
ax_prof.set_yticklabels(["0", "10", "20", "30"], fontsize=5.0, color=INK2)
ax_prof.set_xticks([1, 50, 100, 150, 200])
ax_prof.set_xticklabels(["1", "50", "100", "150", "200"], fontsize=5.0, color=INK2)
ax_prof.set_ylabel("Cα dist. (Å)", fontsize=5.0, color=INK, labelpad=1.5)
ax_prof.set_xlabel("Adenylate kinase residue", fontsize=5.0, color=INK, labelpad=1.2)
ax_prof.tick_params(length=2.0, width=0.45, color=INK2, pad=1.2)
ax_prof.spines["top"].set_visible(False)
ax_prof.spines["right"].set_visible(False)
ax_prof.spines["left"].set_linewidth(0.45)
ax_prof.spines["bottom"].set_linewidth(0.45)

# Bottom structural colour key strip
ky2 = H - 2.0
leg_c = [
    (1.5,   "#CFCED0", "#A6A5A2", "fixed structure (translucent)"),
    (45.5,  COBALT,    "none",    "ICARUS2 body (N-half / CORE)"),
    (93.5,  ORANGE,    "none",    "ICARUS2 body (C-half / LID)"),
    (139.0, "#E4C4C4", MISS_FG,   "unaligned (left) or >5 Å (right)"),
]
for lx_c, fc_, ec_, lab_ in leg_c:
    ax.add_patch(Rectangle((lx_c, ky2 - 1.45), 2.7, 1.65, fc=fc_, ec=ec_, lw=0.45))
    text(lx_c + 3.4, ky2, lab_, size=5.1, color=INK2)

S.save(fig, "fig2")
C.write_values("fig2", OUT_ROWS)
print(f"Saved fig2.png/pdf with {len(OUT_ROWS)} rows")
