#!/usr/bin/env python3
"""Figure 1 (Nature Biotechnology redesign) for ICARUS2 (v2.21.0).

Shows:
  a  Swapped SH3-SH2 domains (ABL1 vs CRKL): domain-order schematic, rigid (TM-align) vs
     two-body (ICARUS2) 3D superpositions at identical scale, and aligned 96-pair 1D
     reference-pair recovery barcodes (48/96 vs 91/96).
  b  Protein Peeling hierarchy (6 levels) & Ca-Ca contact map (< 8 A) for ABL1, highlighting
     the two chosen rigid bodies B1 (SH3, 64-121) and B2 (SH2, 122-202).
  c  Five-step pairwise alignment engine with bespoke algorithmic diagrams and exact v2.21.0
     score card (E-value 5.9 x 10^-3, P(homology) = 0.98).
  d  All five ICARUS2 CLI commands (align for flexible/rigid pairwise comparisons, search with
     fast/default/exhaustive + GPU, cluster -> ICARUS2 (sensitive), msa with 3D consensus & star,
     and multimer for flexible/permuted complexes).

Outputs: paper/figures/out/fig1.{png,pdf}, fig1_preview.png, fig1_values.tsv.
"""
import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path
import numpy as np
from PIL import Image

import nmstyle as S
import v221common as C

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = S.ROOT
OUT = S.OUT
BUILD = C.asset_dir("fig1_build")
EX_OLD = os.path.join(ROOT, "data", "report_2026-10", "examples", "ex3_sh3_sh2_order")
EX_V221 = os.path.join(ROOT, "data", "v221_rerun", "examples", "paper", "ex3_sh3_sh2_order", "runs", "icarus")

# ---------------------------------------------------------------- Nature Biotechnology palette (strict neutral text)
INK = "#1a1a1a"
INK2 = "#46453f"
MUTED = "#767b86"
HAIR = "#D6D9E0"
CARD_BG = "#F6F7F9"
CARD_EDGE = "#DFE3EA"

COBALT = "#1D5FB8"       # ICARUS2 signature cobalt blue (SH3 / B1)
NAVY = "#133F7B"         # Deep navy accent (fills/strokes only, never text)
COBALT_L = "#8CB9EE"     # Light cobalt
ORANGE = "#E8602C"       # SH2 / B2 / accent contrast
ORANGE_L = "#F6B497"
TEAL = "#198A77"         # Cluster / Multimer secondary accent
MISS_BG = "#F8DFDF"      # Missed reference-pair fill
MISS_FG = "#C84B4B"      # Missed reference-pair border
GREY_T = "#CBC9C4"       # Fixed CRKL structure
SANS = "Arial"
MONO = "Courier New"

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

W, H = 180.0, 184.0
fig = plt.figure(figsize=(W * S.MM, H * S.MM), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")


def text(x, y, s, size=6.0, color=INK, weight="normal", ha="left", va="baseline", family=SANS, style="normal", **kw):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
                   family=family, style=style, **kw)


def panel_title(x, y, let, title):
    text(x, y, let, size=8.0, weight="bold", color=INK, va="top")
    text(x + 3.8, y + 0.3, title, size=6.7, weight="bold", color=INK, va="top")


def rbox(x, y, w, h, fc="white", ec=HAIR, lw=0.5, r=1.4, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(x0, y0, x1, y1, color=INK2, lw=0.65, ms=4.5, z=3, **kw):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms,
                                 color=color, lw=lw, zorder=z, shrinkA=0, shrinkB=0, **kw))


def autocrop_box(path, pad=10):
    a = np.array(Image.open(path).convert("RGBA"))
    ys, xs = np.where(a[:, :, 3] > 8)
    return (max(int(xs.min()) - pad, 0), max(int(ys.min()) - pad, 0),
            min(int(xs.max()) + pad, a.shape[1]), min(int(ys.max()) + pad, a.shape[0]))


def place_image(path, x, y, w, h, box=None, z=2, scale=None):
    im = Image.open(path).convert("RGBA")
    box = box or autocrop_box(path)
    im = im.crop(box)
    iw, ih = im.size
    s = scale if scale is not None else min(w / iw, h / ih)
    nw, nh = iw * s, ih * s
    x0, y0 = x + (w - nw) / 2, y + (h - nh) / 2
    ax.imshow(np.asarray(im), extent=(x0, x0 + nw, y0 + nh, y0), zorder=z, interpolation="lanczos")
    return lambda px, py: (x0 + (px - box[0]) * s, y0 + (py - box[1]) * s)


def ribbon_band(x0a, x0b, y0, x1a, x1b, y1, color, alpha=0.26, z=1):
    ym = (y0 + y1) / 2
    verts = [(x0a, y0), (x0a, ym), (x1a, ym), (x1a, y1),
             (x1b, y1), (x1b, ym), (x0b, ym), (x0b, y0), (x0a, y0)]
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
             Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), fc=color, ec="none", alpha=alpha, zorder=z))


def read_ca(path, chain=None):
    res, xyz = [], []
    for line in open(path):
        if line.startswith("ATOM") and line[12:16].strip() == "CA" and (chain is None or line[21] == chain):
            res.append(int(line[22:26]))
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.array(res), np.array(xyz)


def centroid(res, xyz, a, b):
    m = (res >= a) & (res <= b)
    return xyz[m].mean(axis=0)


# ---------------------------------------------------------------- Load verified v2.21.0 data
P_JSON = os.path.join(EX_V221, "bcsh004a_vs_bcsh004b.json")
P_PAIRS = os.path.join(EX_V221, "bcsh004a_vs_bcsh004b.pairs.tsv")
P_SUP = os.path.join(EX_V221, "bcsh004a_vs_bcsh004b.superposed.pdb")
P_REF = os.path.join(EX_OLD, "inputs", "reference.tsv")
P_SC = os.path.join(EX_OLD, "scores.tsv")
P_TMOUT = os.path.join(EX_OLD, "runs", "tmalign", "stdout.out")
P_PS = os.path.join(ROOT, "icarus-rs", "docs", "PSEUDOCODE_SEARCH.md")
P_TM = os.path.join(ROOT, "data", "v221_timing", "TIMINGS_V221.md")

aln = json.load(open(P_JSON))
assert aln["icarus_version"] == "2.21.0"
levels = [[(int(u["start"]["resid"]), int(u["end"]["resid"])) for u in lev] for lev in aln["pu_levels"]]
bodies = [(int(b["start"]["resid"]), int(b["end"]["resid"]),
           int(b["target"]["start"]["resid"]), int(b["target"]["end"]["resid"])) for b in aln["bodies"]]
sc = aln["scores"]
(sh3_a0, sh3_a1, sh3_c0, sh3_c1), (sh2_a0, sh2_a1, sh2_c0, sh2_c1) = bodies

abl_res, abl_xyz = read_ca(os.path.join(EX_OLD, "inputs", "bcsh004a.pdb"))
crkl_res, crkl_xyz = read_ca(os.path.join(EX_OLD, "inputs", "bcsh004b.pdb"))
rig_res, rig_xyz = read_ca(os.path.join(EX_OLD, "runs", "tmalign", "moved.pdb"))
ica_res, ica_xyz = read_ca(P_SUP, "A")

off_rigid = float(np.linalg.norm(centroid(rig_res, rig_xyz, sh3_a0, sh3_a1) - centroid(crkl_res, crkl_xyz, sh3_c0, sh3_c1)))
off_icarus = float(np.linalg.norm(centroid(ica_res, ica_xyz, sh3_a0, sh3_a1) - centroid(crkl_res, crkl_xyz, sh3_c0, sh3_c1)))

# Parse exact 96 reference pairs and hit vectors for TM-align and ICARUS2 v2.21.0
ref_rows = list(csv.DictReader(open(P_REF), delimiter="\t"))
ref_pairs = [(int(r["residue1"].split(".")[1]), int(r["residue2"].split(".")[1])) for r in ref_rows]

tm_lines = open(P_TMOUT).read().splitlines()
for idx_l, ln in enumerate(tm_lines):
    if ln.startswith('(":" denotes'):
        s1_tm, _, s2_tm = tm_lines[idx_l + 1], tm_lines[idx_l + 2], tm_lines[idx_l + 3]
        break
tm_pairs = set()
i1 = i2 = 0
for c1, c2 in zip(s1_tm, s2_tm):
    a1 = int(abl_res[i1]) if c1 != "-" else None
    a2 = int(crkl_res[i2]) if c2 != "-" else None
    if c1 != "-":
        i1 += 1
    if c2 != "-":
        i2 += 1
    if a1 is not None and a2 is not None:
        tm_pairs.add((a1, a2))

ic_pairs = set()
for r in csv.DictReader(open(P_PAIRS), delimiter="\t"):
    if r["resid1"] != "-" and r["resid2"] != "-":
        ic_pairs.add((int(r["resid1"]), int(r["resid2"])))

tm_hits = [p in tm_pairs for p in ref_pairs]
ic_hits = [p in ic_pairs for p in ref_pairs]
is_sh3 = [a <= sh3_a1 for a, _ in ref_pairs]
n_ref = len(ref_pairs)
n_sh3_ref = sum(is_sh3)
n_sh2_ref = n_ref - n_sh3_ref
ref_rigid = sum(tm_hits)
ref_icarus = sum(ic_hits)
assert (n_ref, n_sh3_ref, n_sh2_ref, ref_rigid, ref_icarus) == (96, 43, 53, 48, 91)

scores_old = {}
for line in open(P_SC):
    f = line.rstrip("\n").split("\t")
    if f[0] in ("icarus", "tmalign"):
        scores_old[f[0]] = float(f[4])
tm_rigid = scores_old["tmalign"]

OUT_ROWS = [
    ("a", "TM-align TM-score", f"{tm_rigid:.4f}", "", "", P_SC, "scores.tsv program=tmalign tm"),
    ("a", "ICARUS2 flexible TM-score", f"{sc['tm_flex']:.4f}", "", "", P_JSON, "v2.21.0 json scores/tm_flex"),
    ("a", "reference pairs recovered, TM-align (of 96)", ref_rigid, "", "", P_REF, "exact match vs TM-align stdout (SH3 0/43, SH2 48/53)"),
    ("a", "reference pairs recovered, ICARUS2 (of 96)", ref_icarus, "", "", P_PAIRS, "exact match vs ICARUS2 v2.21.0 pairs.tsv (SH3 43/43, SH2 48/53)"),
    ("a", "SH3 centroid offset, TM-align (A)", f"{off_rigid:.2f}", "", "", P_JSON, "computed from superposed models (ABL1 64-121 vs CRKL 126-181)"),
    ("a", "SH3 centroid offset, ICARUS2 (A)", f"{off_icarus:.2f}", "", "", P_SUP, "computed from v2.21.0 superposed model"),
    ("b", "ABL1 B1 (SH3) residues", f"{sh3_a0}-{sh3_a1}", "", "", P_JSON, "v2.21.0 json bodies[0]"),
    ("b", "ABL1 B2 (SH2) residues", f"{sh2_a0}-{sh2_a1}", "", "", P_JSON, "v2.21.0 json bodies[1]"),
    ("c", "TM rigid (ICARUS2)", f"{sc['tm_rigid']:.4f}", "", "", P_JSON, "v2.21.0 json scores/tm_rigid"),
    ("c", "aligned residues", sc["n_aligned"], "", "", P_JSON, "v2.21.0 json scores/n_aligned"),
    ("c", "core RMSD (A)", f"{sc['rmsd_core']:.2f}", "", "", P_JSON, "v2.21.0 json scores/rmsd_core"),
    ("c", "E-value (ICARUS2 v2.21.0)", f"{sc['evalue']:.6g}", "", "", P_JSON, "v2.21.0 json scores/evalue"),
    ("c", "P(homology) (ICARUS2 v2.21.0)", f"{sc['prob']:.4f}", "", "", P_JSON, "v2.21.0 json scores/prob"),
    ("d", "--fast candidate budget", "550-1800", "", "", P_PS, "PSEUDOCODE_SEARCH.md section 5.8"),
    ("d", "RIPC median wall time (s/pair, 1 core)", 0.0195, "", "", P_TM, "TIMINGS_V221.md set J"),
    ("d", "SISYPHUS median wall time (s/pair, 1 core)", 0.0170, "", "", P_TM, "TIMINGS_V221.md set J"),
]
C.write_values("fig1", OUT_ROWS)

# ================================================================ PANEL A: Swapped domains & recovery
panel_title(1.5, 1.4, "a", "Swapped SH3–SH2 domains of ABL1 and CRKL")

# Left column: domain-order diagram (x = 2.2 .. 24.0)
bx0, bx1 = 2.2, 24.0
yA, yC, bh = 18.8, 39.2, 4.4
a0, a1 = int(abl_res.min()), int(abl_res.max()) + 1
c0, c1 = int(crkl_res.min()), int(crkl_res.max()) + 1


def xpos(r, r0_, r1_):
    return bx0 + (r - r0_) / (r1_ - r0_) * (bx1 - bx0)


ribbon_band(xpos(sh3_a0, a0, a1), xpos(sh3_a1 + 1, a0, a1), yA + bh / 2,
            xpos(sh3_c0, c0, c1), xpos(sh3_c1 + 1, c0, c1), yC - bh / 2, COBALT, alpha=0.24)
ribbon_band(xpos(sh2_a0, a0, a1), xpos(sh2_a1 + 1, a0, a1), yA + bh / 2,
            xpos(sh2_c0, c0, c1), xpos(sh2_c1 + 1, c0, c1), yC - bh / 2, ORANGE, alpha=0.24)

for (r0_, r1_, col, lab) in [(sh3_a0, sh3_a1, COBALT, "SH3"), (sh2_a0, sh2_a1, ORANGE, "SH2")]:
    x0, x1 = xpos(r0_, a0, a1), xpos(r1_ + 1, a0, a1)
    rbox(x0 + 0.15, yA - bh / 2, x1 - x0 - 0.3, bh, fc=col, ec="none", r=0.8, z=3)
    text((x0 + x1) / 2, yA + 0.1, lab, size=5.8, color="white", weight="bold", ha="center", va="center", zorder=4)

ax.plot([xpos(c0, c0, c1), xpos(c1, c0, c1)], [yC, yC], color=GREY_T, lw=1.4, solid_capstyle="round", zorder=2)
for (r0_, r1_, lab) in [(sh2_c0, sh2_c1, "SH2"), (sh3_c0, sh3_c1, "SH3")]:
    x0, x1 = xpos(r0_, c0, c1), xpos(r1_ + 1, c0, c1)
    rbox(x0 + 0.15, yC - bh / 2, x1 - x0 - 0.3, bh, fc=GREY_T, ec="#AEACA6", lw=0.35, r=0.8, z=3)
    text((x0 + x1) / 2, yC + 0.1, lab, size=5.8, color=INK, weight="bold", ha="center", va="center", zorder=4)

text(bx0, yA - bh / 2 - 2.0, "ABL1", size=6.2, weight="bold")
text(bx0 + 7.6, yA - bh / 2 - 2.0, "(moved)", size=5.3, color=MUTED)
text(bx0, yC + bh / 2 + 3.4, "CRKL", size=6.2, weight="bold")
text(bx0 + 7.9, yC + bh / 2 + 3.4, "(fixed)", size=5.3, color=MUTED)
text(bx0, yC + bh / 2 + 7.4, "Reversed order &\ndifferent domain\norientation", size=5.3,
     color=INK2, va="top", linespacing=1.30)

# Middle & Right cards: 3D renders + unmistakable 96-pair 1D recovery barcode directly beneath
crops = {png: autocrop_box(os.path.join(BUILD, png), pad=10) for png in ("a_rigid.png", "a_icarus.png")}
hx, hw, hy, hh = 26.5, 47.0, 6.6, 58.2
IMG_W, IMG_H = hw - 2.4, 31.2
SCALE_A = min(min(IMG_W / (b[2] - b[0]), IMG_H / (b[3] - b[1])) for b in crops.values())

mk = {}
for line in open(os.path.join(BUILD, "a_markers.tsv")).read().splitlines()[1:]:
    p = line.split("\t")
    mk[p[0]] = (float(p[1]), float(p[2]))

cards_a = [
    ("a_rigid.png", "Rigid superposition", "TM-align", tm_rigid, ref_rigid, tm_hits, False),
    ("a_icarus.png", "ICARUS2 (two rigid bodies)", "each domain superposed independently", sc["tm_flex"], ref_icarus, ic_hits, True),
]

for k, (png, head, sub, tm_val, refp, hits_vec, is_ic) in enumerate(cards_a):
    x = hx + k * (hw + 1.8)
    rbox(x, hy, hw, hh, fc="white",
         ec=COBALT if is_ic else CARD_EDGE, lw=0.85 if is_ic else 0.55, r=1.8, z=0)
    text(x + hw / 2, hy + 3.9, head, size=6.4, weight="bold", color=INK, ha="center")
    text(x + hw / 2, hy + 6.7, sub, size=5.1, color=MUTED, ha="center")

    to_mm = place_image(os.path.join(BUILD, png), x + 1.2, hy + 7.6, IMG_W, IMG_H, box=crops[png], scale=SCALE_A)

    if not is_ic:
        p0, p1 = np.array(to_mm(*mk["sh3_rigid"])), np.array(to_mm(*mk["sh3_crkl"]))
        ax.annotate("", xy=p1, xytext=p0,
                    arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=0.65, mutation_scale=4.5, shrinkA=0, shrinkB=0),
                    zorder=6)
        for p in (p0, p1):
            ax.add_patch(Circle(p, 0.50, fc="white", ec=INK, lw=0.5, zorder=7))
        m = p0 + 0.48 * (p1 - p0)
        d_v = (p1 - p0) / np.linalg.norm(p1 - p0)
        nrm = np.array([d_v[1], -d_v[0]])
        if nrm[1] > 0:
            nrm = -nrm
        lab_p = m + nrm * 3.5
        text(lab_p[0], lab_p[1], f"{off_rigid:.0f} Å", size=6.4, weight="bold", color=INK, ha="center", va="center",
             zorder=7, bbox=dict(fc="white", ec="none", pad=0.45, alpha=0.88))
    else:
        p1 = np.array(to_mm(*mk["sh3_crkl"]))
        text(min(p1[0] - 1.0, x + hw - 11.5), hy + 36.2, f"SH3 within {off_icarus:.1f} Å",
             size=5.4, weight="bold", color=INK, ha="center", zorder=7,
             bbox=dict(fc="white", ec="none", pad=0.35, alpha=0.88))

    # --- 1D reference-pair recovery track directly beneath structure (96 reference pairs) ---
    ty_lbl = hy + 41.6
    ty_bar = hy + 43.0
    bar_h = 3.8
    bx_l = x + 3.0
    bx_w = hw - 6.0
    gap_dom = 1.6
    w_sh3 = (bx_w - gap_dom) * (n_sh3_ref / n_ref)
    w_sh2 = (bx_w - gap_dom) * (n_sh2_ref / n_ref)
    x_sh3 = bx_l
    x_sh2 = bx_l + w_sh3 + gap_dom

    # Background boxes for SH3 and SH2 reference tracks
    ax.add_patch(Rectangle((x_sh3, ty_bar), w_sh3, bar_h, fc=MISS_BG, ec=MISS_FG if not is_ic else COBALT, lw=0.4, zorder=2))
    ax.add_patch(Rectangle((x_sh2, ty_bar), w_sh2, bar_h, fc=MISS_BG, ec=ORANGE, lw=0.4, zorder=2))

    # Draw individual recovered ticks (every single one of the 96 real reference pairs)
    sh3_hits = [h for h, s in zip(hits_vec, is_sh3) if s]
    sh2_hits = [h for h, s in zip(hits_vec, is_sh3) if not s]
    cw3 = w_sh3 / n_sh3_ref
    for i, hit in enumerate(sh3_hits):
        if hit:
            ax.add_patch(Rectangle((x_sh3 + i * cw3, ty_bar + 0.15), cw3 * 0.92, bar_h - 0.3,
                                   fc=COBALT, ec="none", zorder=3))
    cw2 = w_sh2 / n_sh2_ref
    for i, hit in enumerate(sh2_hits):
        if hit:
            ax.add_patch(Rectangle((x_sh2 + i * cw2, ty_bar + 0.15), cw2 * 0.92, bar_h - 0.3,
                                   fc=ORANGE, ec="none", zorder=3))

    # Explicit domain recovery counts right above the track (neutral dark ink)
    text(x_sh3 + w_sh3 / 2, ty_lbl, f"SH3: {sum(sh3_hits)}/{n_sh3_ref}",
         size=5.2, weight="bold", color=INK, ha="center")
    text(x_sh2 + w_sh2 / 2, ty_lbl, f"SH2: {sum(sh2_hits)}/{n_sh2_ref}",
         size=5.2, weight="bold", color=INK, ha="center")
    if not is_ic:
        text(x_sh3 + w_sh3 / 2, ty_bar + bar_h / 2 + 0.1, f"missed ({off_rigid:.0f} Å)", size=5.0,
             color=INK, weight="bold", ha="center", va="center", zorder=4)

    # Crisp bottom summary metrics
    pct = round(100.0 * refp / n_ref)
    text(x + hw / 2, hy + 51.4, f"TM-score {tm_val:.2f}", size=6.6, weight="bold",
         color=INK, ha="center")
    text(x + hw / 2, hy + 55.3, f"{refp}/{n_ref} reference pairs ({pct}%)", size=5.5,
         weight="bold" if is_ic else "normal", color=INK if is_ic else INK2, ha="center")

# Clean explicit legend bar under Panel a
ky = hy + hh + 3.4
leg_a = [
    (GREY_T, "#AEACA6", "CRKL (fixed)"),
    (COBALT, "none", "ABL1 SH3 (B1)"),
    (ORANGE, "none", "ABL1 SH2 (B2)"),
    (MISS_BG, MISS_FG, "missed ref. pair"),
]
lx_cur = 2.2
for fc_, ec_, lab_ in leg_a:
    ax.add_patch(Rectangle((lx_cur, ky - 1.45), 2.8, 1.7, fc=fc_, ec=ec_, lw=0.45))
    text(lx_cur + 3.6, ky, lab_, size=5.3, color=INK2)
    lx_cur += 3.6 + len(lab_) * 1.15 + 4.8

# ================================================================ PANEL B: Protein Peeling & contact map
bx = 125.0
panel_title(bx, 1.4, "b", "Protein Peeling of ABL1")

mx0, mx1 = bx + 15.6, bx + 52.6
iy0, lev_h = 6.6, 1.95
n_lev = len(levels)
iy1 = iy0 + n_lev * lev_h
cy0 = iy1 + 1.5
cy1 = cy0 + (mx1 - mx0)
r0, r1 = int(abl_res.min()), int(abl_res.max()) + 1


def rx(r):
    return mx0 + (r - r0) / (r1 - r0) * (mx1 - mx0)


def ry_(r):
    return cy0 + (r - r0) / (r1 - r0) * (cy1 - cy0)


# Draw 6 PU hierarchy levels (level 1 = 64-124 / 125-202)
for li, lev in enumerate(levels):
    y = iy0 + li * lev_h
    for (s_, e_) in lev:
        if li == 1 and s_ == 64:
            fc = COBALT
        elif li == 1 and e_ == 202:
            fc = ORANGE
        elif li > 1 and e_ <= 124:
            fc = COBALT_L
        elif li > 1 and s_ >= 125:
            fc = ORANGE_L
        else:
            fc = "#D8D7D2"
        ax.add_patch(Rectangle((rx(s_) + 0.14, y + 0.14), rx(e_ + 1) - rx(s_) - 0.28, lev_h - 0.28,
                               fc=fc, ec="none", zorder=3))

text(mx0 - 1.2, iy0 + lev_h * 0.55, "whole chain", size=5.0, color=MUTED, ha="right", va="center")
text(mx0 - 1.2, iy0 + lev_h * 1.55, "level 2 PUs", size=5.0, color=INK, weight="bold", ha="right", va="center")
text(mx0 - 1.2, iy0 + lev_h * (n_lev - 0.45), "finest units", size=5.0, color=MUTED, ha="right", va="center")

# Contact map (< 8 A, |i-j| >= 3, full symmetric matrix)
d_mat = np.linalg.norm(abl_xyz[:, None, :] - abl_xyz[None, :, :], axis=2)
ii, jj = np.where((d_mat < 8.0) & (np.abs(np.subtract.outer(abl_res, abl_res)) >= 3))
ax.add_patch(Rectangle((mx0, cy0), mx1 - mx0, cy1 - cy0, fc="white", ec=HAIR, lw=0.55, zorder=1))
ax.plot([mx0, mx1], [cy0, cy1], color="#D6D9E0", lw=0.4, zorder=1.2)
cell = (mx1 - mx0) / (r1 - r0)
for i, j in zip(ii, jj):
    ax.add_patch(Rectangle((rx(abl_res[j]), ry_(abl_res[i])), cell, cell, fc="#383A40", ec="none", zorder=2))

# Shade finest units along diagonal
for (s_, e_) in levels[-1]:
    col = COBALT if e_ <= 124 else ORANGE
    ax.add_patch(Rectangle((rx(s_), ry_(s_)), rx(e_ + 1) - rx(s_), ry_(e_ + 1) - ry_(s_),
                           fc=col, alpha=0.14, ec="none", zorder=1.5))

# Outline chosen v2.21.0 bodies B1 (64-121) and B2 (122-202)
for (s_, e_), col in [((sh3_a0, sh3_a1), COBALT), ((sh2_a0, sh2_a1), ORANGE)]:
    ax.add_patch(Rectangle((rx(s_), ry_(s_)), rx(e_ + 1) - rx(s_), ry_(e_ + 1) - ry_(s_),
                           fc="none", ec=col, lw=1.0, zorder=4))

for r in (64, 122, 202):
    ax.plot([rx(r + 0.5)] * 2, [cy1, cy1 + 0.8], color=MUTED, lw=0.45)
    text(rx(r + 0.5), cy1 + 2.7, str(r), size=5.0, color=MUTED, ha="center")
text((mx0 + mx1) / 2, cy1 + 5.4, "ABL1 residue", size=5.1, color=INK2, ha="center")
text(mx0 - 1.2, cy0 + 1.4, "contacts\n(C$\\alpha$–C$\\alpha$\n< 8 Å)", size=5.0, color=MUTED,
     ha="right", va="top", linespacing=1.22)

# Clean legend in left column beside contact map so full symmetric matrix stays unobstructed
lx, ly = bx + 0.2, cy0 + 17.5
for i, (lab_, col_) in enumerate([("B1: SH3", COBALT),
                                  ("B2: SH2", ORANGE)]):
    ax.add_patch(Rectangle((lx, ly + i * 3.9 - 1.25), 2.1, 1.5, fc=col_, ec="none", zorder=3))
    text(lx + 2.6, ly + i * 3.9, lab_, size=5.0, color=INK, weight="bold")
ax.add_patch(Rectangle((lx, ly + 2 * 3.9 - 1.25), 2.1, 1.5, fc="#383A40", ec="none", zorder=3))
text(lx + 2.6, ly + 2 * 3.9, "< 8 Å", size=5.0, color=INK2)
text(lx, ly + 3 * 3.9 - 0.3, "64–121\n122–202", size=5.0, color=MUTED, va="top", linespacing=1.18)

text(bx + 1.5, cy1 + 7.8, "Cuts to have min. inter-contacts\nand max. intra-contacts",
     size=5.1, color=INK, weight="bold", va="top", linespacing=1.22)

# Subtle section divider
ax.plot([1.5, W - 1.5], [71.0, 71.0], color="#E7E9EE", lw=0.5)

# ================================================================ PANEL C: Five-step pairwise engine
cy = 72.8
panel_title(1.5, cy, "c", "Five-step pairwise alignment engine")

sy0, sh = cy + 5.0, 36.4
sw, gap = 33.8, 2.0
step_titles = ["Seeds", "Score all Protein Units", "Refine", "Assemble", "Score & report"]
step_footers = [
    "8-mer Cα distance seeds",
    "3D grid scores every PU",
    "weighted Kabsch under K(d)",
    "order-free body-subset DP",
    "TM-scores, E-value & P(hom.)",
]

for k in range(5):
    x = 1.5 + k * (sw + gap)
    rbox(x, sy0, sw, sh, fc=CARD_BG, ec=CARD_EDGE, lw=0.5, r=1.6, z=0)
    # Number badge + title
    ax.add_patch(Circle((x + 3.4, sy0 + 3.7), 1.9, fc=NAVY, ec="none", zorder=3))
    text(x + 3.4, sy0 + 3.8, str(k + 1), size=5.6, color="white", weight="bold", ha="center", va="center", zorder=4)
    tsize = 5.55 if k == 1 else 6.0
    text(x + 5.9, sy0 + 4.5, step_titles[k], size=tsize, weight="bold", color=INK)
    # Crisp bottom caption strip
    ax.plot([x + 2.0, x + sw - 2.0], [sy0 + sh - 5.0, sy0 + sh - 5.0], color="#E1E4EB", lw=0.4, zorder=1)
    text(x + sw / 2, sy0 + sh - 2.1, step_footers[k], size=5.1, color=INK2, ha="center")
    if k < 4:
        arrow(x + sw + 0.25, sy0 + 16.8, x + sw + gap - 0.25, sy0 + 16.8, color=NAVY, lw=0.75, ms=4.5)

# --- Step 1: 8-mer fragments with matching internal Cα distances ---
x = 1.5
rot = np.array([[math.cos(0.45), -math.sin(0.45)], [math.sin(0.45), math.cos(0.45)]])
frag = np.array([[0.0, 0.2], [1.8, 1.8], [3.5, 0.3], [5.3, 1.9], [7.0, 0.4], [8.8, 1.8], [10.4, 0.2], [11.8, 1.4]])
chord_pairs = [(0, 7), (0, 4), (3, 7), (2, 6)]
dists = [np.linalg.norm(frag[i] - frag[j]) for i, j in chord_pairs]

for k_, (P, col, lab) in enumerate([
    (frag * 0.85 + [x + 2.8, sy0 + 11.4], COBALT, "query 8-mer"),
    ((frag * 0.85) @ rot.T + [x + 21.0, sy0 + 8.6], "#7C7E84", "target 8-mer"),
]):
    for (i, j) in chord_pairs:
        ax.plot([P[i, 0], P[j, 0]], [P[i, 1], P[j, 1]], color=MUTED, lw=0.38, ls=(0, (1.4, 1.0)), zorder=2)
    ax.plot(P[:, 0], P[:, 1], color=col, lw=1.15, solid_capstyle="round", zorder=3)
    ax.scatter(P[:, 0], P[:, 1], s=5.5, color=col, zorder=4, lw=0)
    sx = x + 3.8 + k_ * 17.6
    for b, dv in enumerate(dists):
        hh_ = dv / max(dists) * 4.6
        ax.add_patch(Rectangle((sx + b * 2.0, sy0 + 25.6 - hh_), 1.4, hh_, fc=col, ec="none", alpha=0.88, zorder=3))
    text(sx + 3.8, sy0 + 28.6, lab, size=5.0, color=INK2, ha="center")
text(x + 17.0, sy0 + 23.4, "≈", size=6.8, color=INK, weight="bold", ha="center", va="center")
text(x + 17.0, sy0 + 19.6, "DME (dRMS) ≤ 1 Å", size=5.0, color=MUTED, ha="center")

# --- Step 2: 3D spatial distance grid + per-residue score track over candidate PUs ---
x = 1.5 + (sw + gap)
ox, oy, cs = x + 5.8, sy0 + 7.2, 3.8
dx_, dy_ = 2.0, -1.35


def iso(i, j, k_):
    return ox + i * cs + k_ * dx_, oy + 2.2 + j * cs * 0.72 + k_ * dy_


for k_ in range(3):
    for j in range(3):
        ax.plot([iso(0, j, k_)[0], iso(3, j, k_)[0]], [iso(0, j, k_)[1], iso(3, j, k_)[1]], color="#CFD3DC", lw=0.4, zorder=1)
    for i in range(4):
        ax.plot([iso(i, 0, k_)[0], iso(i, 2, k_)[0]], [iso(i, 0, k_)[1], iso(i, 2, k_)[1]], color="#CFD3DC", lw=0.4, zorder=1)
for i in range(4):
    for j in range(3):
        ax.plot([iso(i, j, 0)[0], iso(i, j, 2)[0]], [iso(i, j, 0)[1], iso(i, j, 2)[1]], color="#CFD3DC", lw=0.4, zorder=1)
pts = np.array([iso(0.3 + t * 0.25, 0.45 + 0.55 * math.sin(t * 0.8), 0.75 + 0.25 * math.cos(t)) for t in range(11)])
ax.plot(pts[:, 0], pts[:, 1], color=COBALT, lw=1.0, zorder=3)
ax.scatter(pts[:, 0], pts[:, 1], s=5.5, color=COBALT, zorder=4, lw=0)
text(x + sw - 1.8, sy0 + 8.6, "1.25 Å grid", size=5.0, color=MUTED, ha="right")

ty = sy0 + 20.2
rng = np.random.default_rng(7)
vals = np.clip(0.55 + 0.38 * np.sin(np.linspace(0.2, 5.8, 25)) + rng.normal(0, 0.06, 25), 0.12, 1.0)
for i, v in enumerate(vals):
    fc_ = COBALT if i < 9 else (ORANGE if i < 17 else COBALT_L)
    ax.add_patch(Rectangle((x + 3.2 + i * 1.1, ty + 4.2 - 4.2 * v), 0.82, 4.2 * v, fc=fc_, ec="none", alpha=0.88, zorder=3))
for idx_u, (s_, e_, ulab) in enumerate([(0, 9, "PU1"), (9, 17, "PU2"), (17, 25, "PU3")]):
    xa, xb = x + 3.2 + s_ * 1.1, x + 3.2 + e_ * 1.1 - 0.25
    ax.plot([xa, xa, xb, xb], [ty + 4.9, ty + 5.7, ty + 5.7, ty + 4.9], color=INK2, lw=0.48, zorder=3)
    text((xa + xb) / 2, ty + 8.5, ulab, size=5.0, color=INK2, ha="center")

# --- Step 3: Match <-> weighted Kabsch cycle + TM kernel K(d) ---
x = 1.5 + 2 * (sw + gap)
c1x, c2x, cyy = x + 9.1, x + 24.7, sy0 + 12.2
for cx_, lab_, sub_ in [(c1x, "DP match", "banded"), (c2x, "Kabsch", "weighted fit")]:
    rbox(cx_ - 5.9, cyy - 3.5, 11.8, 7.0, fc="white", ec=COBALT, lw=0.75, r=1.4, z=3)
    text(cx_, cyy - 0.6, lab_, size=5.2, color=INK, weight="bold", ha="center", va="center", zorder=4)
    text(cx_, cyy + 1.9, sub_, size=5.0, color=MUTED, ha="center", va="center", zorder=4)
arrow(c1x + 3.2, cyy - 3.8, c2x - 3.2, cyy - 3.8, color=NAVY, lw=0.7, ms=4, connectionstyle="arc3,rad=-0.36")
arrow(c2x - 3.2, cyy + 3.8, c1x + 3.2, cyy + 3.8, color=NAVY, lw=0.7, ms=4, connectionstyle="arc3,rad=-0.36")

text(x + sw / 2, sy0 + 21.4, r"$K(d)=1/(1+d^{2}/d_{0}^{2})$", size=5.6, color=INK, ha="center", va="center")
kx0, ky0, kw, kh = x + 5.5, sy0 + 23.4, 22.8, 4.5
dd = np.linspace(0, 8, 120)
d0_ex = 2.6
kk = 1.0 / (1.0 + (dd / d0_ex) ** 2)
xs_k = kx0 + dd / 8.0 * kw
ys_k = ky0 + kh - kh * kk
ax.fill_between(xs_k, ky0 + kh, ys_k, color=COBALT, alpha=0.14, zorder=2)
ax.plot(xs_k, ys_k, color=COBALT, lw=1.0, zorder=3)
ax.plot([kx0, kx0 + kw], [ky0 + kh, ky0 + kh], color=INK2, lw=0.45)
ax.plot([kx0, kx0], [ky0, ky0 + kh], color=INK2, lw=0.45)
xd0 = kx0 + d0_ex / 8.0 * kw
ax.plot([xd0, xd0], [ky0 + kh, ky0 + kh / 2], color=ORANGE, lw=0.5, ls="--", zorder=3)
ax.plot([xd0], [ky0 + kh / 2], "o", ms=2.2, color=ORANGE, zorder=4)
text(xd0 + 1.4, ky0 + kh / 2 - 0.3, r"$d_0$", size=5.0, color=INK, weight="bold")
text(kx0 + kw, ky0 + kh + 2.2, r"distance $d$", size=5.0, color=MUTED, ha="right")

# --- Step 4: Order-independent body-subset DP matrix + objective ---
x = 1.5 + 3 * (sw + gap)
lx0, ly0, lw_, lh = x + 8.8, sy0 + 7.0, 17.5, 12.8
ax.add_patch(Rectangle((lx0, ly0), lw_, lh, fc="white", ec=HAIR, lw=0.55, zorder=1))
for i in range(1, 6):
    ax.plot([lx0, lx0 + lw_], [ly0 + i * lh / 6] * 2, color="#ECEEF2", lw=0.35, zorder=1.5)
for i in range(1, 8):
    ax.plot([lx0 + i * lw_ / 8] * 2, [ly0, ly0 + lh], color="#ECEEF2", lw=0.35, zorder=1.5)

# Two non-sequential bodies (B1 SH3 upper-right cobalt, B2 SH2 lower-left orange) with diagonal paths & clear badges
b1x, b1y, b1w, b1h = lx0 + lw_ * 0.58, ly0 + 0.3, lw_ * 0.38, lh * 0.43
b2x, b2y, b2w, b2h = lx0 + lw_ * 0.05, ly0 + lh * 0.45, lw_ * 0.47, lh * 0.52
ax.add_patch(Rectangle((b1x, b1y), b1w, b1h, fc=COBALT, ec=NAVY, lw=0.45, alpha=0.92, zorder=3))
ax.add_patch(Rectangle((b2x, b2y), b2w, b2h, fc=ORANGE, ec="#A63A14", lw=0.45, alpha=0.92, zorder=3))
ax.plot([b1x + 0.7, b1x + b1w - 0.7], [b1y + 0.7, b1y + b1h - 0.7], color="white", lw=0.75, alpha=0.75, ls=(0, (2, 1.2)), zorder=4)
ax.plot([b2x + 0.7, b2x + b2w - 0.7], [b2y + 0.7, b2y + b2h - 0.7], color="white", lw=0.75, alpha=0.75, ls=(0, (2, 1.2)), zorder=4)
text(b1x + b1w - 0.6, b1y + 1.7, "B1", size=5.0, color="white", weight="bold", ha="right", va="center", zorder=5)
text(b2x + b2w - 0.6, b2y + 1.8, "B2", size=5.0, color="white", weight="bold", ha="right", va="center", zorder=5)

text(lx0 + lw_ / 2, ly0 + lh + 2.6, "target (CRKL)", size=5.0, color=INK2, ha="center")
text(lx0 - 1.2, ly0 + lh / 2, "query (ABL1)", size=5.0, color=INK2, ha="right", va="center", rotation=90)
text(x + sw / 2, sy0 + 27.6, r"$\max\;\sum_{b}\,[\,w_b - c(s_b)\,]$", size=5.8, color=INK, ha="center", va="center")

# --- Step 5: Exact v2.21.0 score card (E = 5.9 x 10^-3, zero truncation) ---
x = 1.5 + 4 * (sw + gap)
ev_exp = math.floor(math.log10(sc["evalue"]))
ev_man = sc["evalue"] / (10 ** ev_exp)
card_rows = [
    ("TM flexible", f"{sc['tm_flex']:.2f}", INK, "bold"),
    ("TM rigid", f"{sc['tm_rigid']:.2f}", INK, "normal"),
    ("Bodies", "2 (SH3, SH2)", INK, "normal"),
    ("Aligned", f"{sc['n_aligned']} aa, {sc['rmsd_core']:.2f} Å", INK, "normal"),
    ("E-value", rf"${ev_man:.1f}\times 10^{{{ev_exp}}}$", INK, "bold"),
    ("P(homology)", f"{sc['prob']:.2f}", INK, "bold"),
]
rbox(x + 1.8, sy0 + 6.8, sw - 3.6, 23.0, fc="white", ec=CARD_EDGE, lw=0.45, r=1.2, z=1)
for i, (k_, v_, vc_, vw_) in enumerate(card_rows):
    yy = sy0 + 9.9 + i * 3.62
    text(x + 3.0, yy, k_, size=5.1, color=MUTED)
    text(x + sw - 3.0, yy, v_, size=5.2, color=vc_, weight=vw_, ha="right")
    if i < len(card_rows) - 1:
        ax.plot([x + 3.0, x + sw - 3.0], [yy + 1.25, yy + 1.25], color="#EBEDF2", lw=0.4, zorder=2)

# Subtle section divider
ax.plot([1.5, W - 1.5], [116.2, 116.2], color="#E7E9EE", lw=0.5)

# ================================================================ PANEL D: All 5 commands
dy = 118.0
panel_title(1.5, dy, "d", "Five-command ICARUS2 suite")

# ---- Row 1: icarus align (topologies handled natively) + icarus search ----
r1y, r1h = dy + 4.8, 28.6
r1w, r1g = 87.6, 1.8


def cmd_card_header(x, y, w, h, cmd_s, subtitle, accent=COBALT):
    """Clean white card with subtle top accent rule and hair divider (white-card house style)."""
    rbox(x, y, w, h, fc="white", ec=CARD_EDGE, lw=0.6, r=1.6, z=0)
    ax.plot([x + 1.6, x + w - 1.6], [y + 0.45, y + 0.45], color=accent, lw=1.2, solid_capstyle="round", zorder=0.6)
    ax.plot([x + 1.8, x + w - 1.8], [y + 5.7, y + 5.7], color=HAIR, lw=0.45, zorder=0.6)
    text(x + 2.4, y + 4.2, cmd_s, size=6.3, weight="bold", color=INK, family=MONO)
    text(x + w - 2.4, y + 4.2, subtitle, size=5.3, color=INK2, ha="right")


# Card 1: icarus align (handles hinges, circular permutations & swapped domains natively)
x = 1.5
cmd_card_header(x, r1y, r1w, r1h, "icarus align", "flexible & rigid pairwise", accent=COBALT)
topo_rows = [
    ("hinge", [(0.0, 0.45, 0.0, 0.45, COBALT), (0.53, 1.0, 0.53, 1.0, ORANGE)], "domain motion"),
    ("CP",    [(0.0, 0.46, 0.54, 1.0, COBALT), (0.52, 1.0, 0.0, 0.48, ORANGE)], "circular perm."),
    ("swap",  [(0.0, 0.30, 0.68, 1.0, COBALT), (0.35, 0.65, 0.0, 0.30, TEAL), (0.70, 1.0, 0.35, 0.63, ORANGE)], "domain swap"),
]
mx_m = x + 14.2
mw_m = 21.4
for idx_m, (tname, segs_t, tdesc) in enumerate(topo_rows):
    my = r1y + 8.8 + idx_m * 6.5
    text(x + 2.4, my + 2.0, tname, size=5.2, weight="bold", color=INK, family=MONO)
    yq, yt = my - 0.15, my + 2.85
    if idx_m == 0:
        text(mx_m - 1.1, yq + 1.05, "Q", size=5.0, color=INK2, weight="bold", ha="right")
        text(mx_m - 1.1, yt + 1.05, "T", size=5.0, color=INK2, weight="bold", ha="right")
    ax.add_patch(Rectangle((mx_m, yq), mw_m, 1.25, fc="#E4E6EC", ec="none", zorder=2))
    ax.add_patch(Rectangle((mx_m, yt), mw_m, 1.25, fc="#E4E6EC", ec="none", zorder=2))
    for (qa, qb, ta, tb, col_) in segs_t:
        ax.add_patch(Rectangle((mx_m + qa * mw_m, yq), (qb - qa) * mw_m, 1.25, fc=col_, ec="none", zorder=3))
        ax.add_patch(Rectangle((mx_m + ta * mw_m, yt), (tb - ta) * mw_m, 1.25, fc=col_, ec="none", zorder=3))
        poly_pts = [(mx_m + qa * mw_m, yq + 1.25), (mx_m + qb * mw_m, yq + 1.25),
                    (mx_m + tb * mw_m, yt), (mx_m + ta * mw_m, yt)]
        ax.add_patch(Polygon(poly_pts, closed=True, fc=col_, alpha=0.16, ec="none", zorder=1.5))
    text(mx_m + mw_m + 1.8, my + 2.0, tdesc, size=5.0, color=MUTED)

# Vertical separator inside Card 1
ax.plot([x + 56.8, x + 56.8], [r1y + 7.2, r1y + r1h - 1.8], color="#E7E9EE", lw=0.45)
align_pts = [
    ("Flexible & rigid", "no specialized flags,\n~20 ms/pair on 1 core"),
    ("Outputs", "PDB/mmCIF, PyMOL,\nChimeraX, FASTA, JSON"),
]
for i, (h_, b_) in enumerate(align_pts):
    yy = r1y + 9.6 + i * 9.8
    ax.add_patch(Circle((x + 59.0, yy - 0.6), 0.7, fc=COBALT, ec="none"))
    text(x + 60.8, yy, h_, size=5.4, weight="bold", color=INK)
    text(x + 60.8, yy + 2.6, b_, size=5.0, color=INK2, va="top", linespacing=1.22)

# Card 2: icarus search
x = 1.5 + r1w + r1g
cmd_card_header(x, r1y, r1w, r1h, "icarus search", "3 different modes", accent=COBALT)

nx_g, ny_g, step_g = 9, 5, 3.5
gx0, gy0 = x + 3.4, r1y + 10.3
R_D = 0.90
cand_dots = {(1, 1), (2, 2), (6, 1)}
lend_edges = [((2, 2), (4, 3)), ((2, 2), (1, 4)), ((6, 1), (7, 3)), ((6, 1), (8, 0))]
rel_dots = {b_ for _, b_ in lend_edges}
for i in range(nx_g):
    for j in range(ny_g):
        px, py = gx0 + i * step_g, gy0 + j * step_g
        if (i, j) in cand_dots:
            ax.add_patch(Circle((px, py), R_D, fc=NAVY, ec="none", zorder=3))
        elif (i, j) in rel_dots:
            ax.add_patch(Circle((px, py), R_D, fc=COBALT_L, ec=COBALT, lw=0.35, zorder=3))
        else:
            ax.add_patch(Circle((px, py), R_D * 0.82, fc="white", ec="#9BA0AA", lw=0.45, zorder=3))
for a_, b_ in lend_edges:
    p0 = np.array([gx0 + a_[0] * step_g, gy0 + a_[1] * step_g])
    p1 = np.array([gx0 + b_[0] * step_g, gy0 + b_[1] * step_g])
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    arrow(*(p0 + u * 1.15), *(p1 - u * 1.2), color=COBALT, lw=0.6, ms=3.8, connectionstyle="arc3,rad=0.22", z=4)

sx_r = x + 37.8
search_rows = [
    ("--fast", "550–1,800 index candidates", "fast"),
    ("default", "candidates + relative expansion", "rel"),
    ("--exhaustive", "all targets (two-pass + GPU)", "all"),
]
for i, (k_, v_, mk_) in enumerate(search_rows):
    yy = r1y + 10.6 + i * 6.1
    if mk_ == "fast":
        ax.add_patch(Circle((sx_r, yy - 0.7), 0.9, fc=NAVY, ec="none"))
    elif mk_ == "rel":
        ax.add_patch(Circle((sx_r - 1.0, yy - 0.7), 0.85, fc=NAVY, ec="none"))
        ax.add_patch(Circle((sx_r + 1.0, yy - 0.7), 0.85, fc=COBALT_L, ec=COBALT, lw=0.35))
    else:
        ax.add_patch(Circle((sx_r, yy - 0.7), 0.85, fc="white", ec="#9BA0AA", lw=0.5))
    text(sx_r + 2.8, yy, k_, size=5.3, weight="bold", color=INK, family=MONO if k_.startswith("--") else SANS)
    text(sx_r + 2.8, yy + 2.5, v_, size=5.0, color=INK2)

# ---- Row 2: icarus cluster + icarus msa + icarus multimer ----
r2y, r2h = r1y + r1h + 1.8, 29.2
r2w, r2g = 57.8, 1.8

# Card 3: icarus cluster -> ICARUS2 reranking
x = 1.5
cmd_card_header(x, r2y, r2w, r2h, "icarus cluster", "ICARUS2 reranking", accent=TEAL)

tx0, tx1 = x + 4.8, x + 32.2
ty_top, ty_bot = r2y + 8.2, r2y + 18.6
leaves_x = np.linspace(tx0 + 1.0, tx1 - 1.0, 8)


def join(ax_, xa, ya, xb, yb, yh, col, lw=0.8):
    ax_.plot([xa, xa, xb, xb], [ya, yh, yh, yb], color=col, lw=lw, solid_capstyle="round", zorder=3)


join(ax, leaves_x[0], ty_bot, leaves_x[1], ty_bot, ty_bot - 2.4, COBALT)
join(ax, (leaves_x[0] + leaves_x[1]) / 2, ty_bot - 2.4, leaves_x[2], ty_bot, ty_bot - 4.1, COBALT)
join(ax, leaves_x[3], ty_bot, leaves_x[4], ty_bot, ty_bot - 2.0, TEAL)
join(ax, (leaves_x[3] + leaves_x[4]) / 2, ty_bot - 2.0, leaves_x[5], ty_bot, ty_bot - 3.8, TEAL)
join(ax, leaves_x[6], ty_bot, leaves_x[7], ty_bot, ty_bot - 3.0, ORANGE)
c1_x = ((leaves_x[0] + leaves_x[1]) / 2 + leaves_x[2]) / 2
c2_x = ((leaves_x[3] + leaves_x[4]) / 2 + leaves_x[5]) / 2
c3_x = (leaves_x[6] + leaves_x[7]) / 2
join(ax, c1_x, ty_bot - 4.1, c2_x, ty_bot - 3.8, ty_top + 3.0, NAVY, lw=0.85)
join(ax, (c1_x + c2_x) / 2, ty_top + 3.0, c3_x, ty_bot - 3.0, ty_top + 0.8, MUTED, lw=0.75)

ax.plot([tx0 - 1.0, tx1 + 1.0], [ty_top + 0.8, ty_top + 0.8], color=MUTED, lw=0.45, ls="--", zorder=2)
text(tx1 + 1.8, ty_top + 1.3, "floor", size=5.0, color=MUTED)
ax.plot([leaves_x[1]], [ty_bot - 4.5], "*", ms=4.5, color=ORANGE, zorder=5)
text(tx1 + 1.8, ty_top + 5.8, "query\nplaced in\nfamily tree", size=5.0, color=INK, weight="bold", va="top", linespacing=1.18)
for idx_l, lx_ in enumerate(leaves_x):
    col_l = COBALT if idx_l < 3 else (TEAL if idx_l < 6 else ORANGE)
    ax.add_patch(Circle((lx_, ty_bot), 0.65, fc=col_l, ec="none", zorder=4))

text(x + 2.4, r2y + 23.2, "UPGMA database tree (.ict)", size=5.1, weight="bold", color=INK)
text(x + 2.4, r2y + 26.8, "Used to rerank hits for ICARUS2", size=5.0, color=INK2)

# Card 4: icarus msa (1-letter amino acid grid in Courier New >= 5.0 pt)
x = 1.5 + (r2w + r2g)
cmd_card_header(x, r2y, r2w, r2h, "icarus msa", "multiple alignment", accent=COBALT)

cx0, cy0_ = x + 3.2, r2y + 8.3
for i in range(5):
    t_ = np.linspace(0, 1, 24)
    ax.plot(cx0 + t_ * 7.4, cy0_ + i * 2.42 + 0.4 * np.sin(t_ * 8 + i), color="#8F94A0", lw=0.75, zorder=2)
    arrow(cx0 + 7.9, cy0_ + i * 2.42, cx0 + 12.6, cy0_ + 4.84, color="#B7BCC6", lw=0.4, ms=2.5)
ax.add_patch(Circle((cx0 + 16.4, cy0_ + 4.84), 3.65, fc="white", ec=COBALT, lw=0.75, zorder=3))
text(cx0 + 16.4, cy0_ + 4.94, "3D\nmodel", size=5.0, color=INK, weight="bold", ha="center", va="center", linespacing=0.98, zorder=4)
arrow(cx0 + 20.4, cy0_ + 4.84, x + 28.2, cy0_ + 4.84, color=NAVY, lw=0.6, ms=3.5)

mx_ = x + 29.0
seqs_msa = ["MKV-LYDF", "MRVALYDY", "-KVALFDF", "MKI-LYEF", "MRVALYDF"]
for i, sq in enumerate(seqs_msa):
    for j, ch in enumerate(sq):
        yy = cy0_ + i * 2.42
        if ch != "-":
            fc = "#D4E4F9" if j in (1, 4, 5, 7) else "#EFF0F4"
            ax.add_patch(Rectangle((mx_ + j * 3.1, yy - 1.05), 2.8, 2.1, fc=fc, ec="none", zorder=2))
            text(mx_ + j * 3.1 + 1.4, yy + 0.02, ch, size=5.0, weight="bold", color=INK,
                 ha="center", va="center", family="Courier New", zorder=3)

text(x + 2.4, r2y + 23.2, "3D consensus model", size=5.1, weight="bold", color=INK)
text(x + 2.4, r2y + 26.8, "--method star", size=5.0, weight="bold", color=INK, family=MONO)
text(x + 18.2, r2y + 26.8, "for rearranged domains", size=5.0, color=INK2)

# Card 5: icarus multimer
x = 1.5 + 2 * (r2w + r2g)
cmd_card_header(x, r2y, r2w, r2h, "icarus multimer", "protein complexes", accent=ORANGE)


def draw_subunit(cx_, cy_, rx_, ry_, ang_deg, fc_, ec_, alpha=0.92, z=3):
    t_ = np.linspace(0, 2 * math.pi, 32)
    th = math.radians(ang_deg)
    xs_ = cx_ + rx_ * np.cos(t_) * math.cos(th) - ry_ * np.sin(t_) * math.sin(th)
    ys_ = cy_ + rx_ * np.cos(t_) * math.sin(th) + ry_ * np.sin(t_) * math.cos(th)
    ax.add_patch(Polygon(np.column_stack([xs_, ys_]), closed=True, fc=fc_, ec=ec_, lw=0.5, alpha=alpha, zorder=z))


lcx, lcy = x + 12.0, r2y + 13.4
for (dx1, dy1, ang, col_) in [(-3.5, -2.4, 18, GREY_T), (3.5, -2.4, -18, GREY_T),
                              (-3.5, 2.4, -18, GREY_T), (3.5, 2.4, 18, GREY_T)]:
    draw_subunit(lcx + dx1, lcy + dy1, 2.9, 1.75, ang, col_, "#9D9B95", alpha=0.85, z=2)
text(lcx, r2y + 19.4, "complex pair", size=5.0, color=MUTED, ha="center")

arrow(x + 19.6, lcy, x + 26.0, lcy, color=NAVY, lw=0.7, ms=4.0)
text(x + 22.8, lcy - 2.3, "groups", size=5.0, color=INK, weight="bold", ha="center")

rcx, rcy = x + 36.0, r2y + 13.4
for (dx1, dy1, ang) in [(-3.5, -2.4, 18), (3.5, -2.4, -18), (-3.5, 2.4, -18), (3.5, 2.4, 18)]:
    draw_subunit(rcx + dx1, rcy + dy1, 2.9, 1.75, ang, GREY_T, "#AEACA6", alpha=0.45, z=2)
draw_subunit(rcx - 3.5, rcy - 2.4, 2.9, 1.75, 18, TEAL, "#106153", alpha=0.92, z=3)
draw_subunit(rcx + 3.5, rcy - 2.4, 2.9, 1.75, -18, TEAL, "#106153", alpha=0.92, z=3)
draw_subunit(rcx - 3.4, rcy + 2.5, 2.9, 1.75, -14, COBALT, NAVY, alpha=0.92, z=3)
draw_subunit(rcx + 3.4, rcy + 2.5, 2.9, 1.75, 14, ORANGE, "#A63A14", alpha=0.92, z=3)
arrow(rcx + 7.4, rcy + 0.6, rcx + 7.4, rcy + 4.2, color=ORANGE, lw=0.65, ms=3.5, connectionstyle="arc3,rad=-0.45", z=4)
text(rcx + 11.4, rcy + 2.7, "θ, Δz", size=5.0, weight="bold", color=INK, ha="center")
text(rcx, r2y + 19.4, "rigid-group fit", size=5.0, color=INK, weight="bold", ha="center")

text(x + 2.4, r2y + 23.2, "Flexible, multi-group & permuted complexes", size=5.0, weight="bold", color=INK)
text(x + 2.4, r2y + 26.8, "Chain assignment + 3DComplex DB search", size=5.0, color=INK2)

S.save(fig, "fig1")
print(f"Saved fig1.png/pdf: offsets rigid {off_rigid:.1f} A, icarus {off_icarus:.1f} A; ref {ref_icarus}/{n_ref} vs {ref_rigid}/{n_ref}; E={sc['evalue']:.2e}")
