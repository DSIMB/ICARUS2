#!/usr/bin/env python3
"""Figure 6 (NEW Main Figure — Nature Biotechnology design) for ICARUS2 (v2.21.0): Multimeric Complexes.

Five-panel publication figure showcasing `icarus multimer`:
  a  Aspartate transcarbamoylase T/R states (1RAB vs 8ATC, 12 chains, 2,778 aa):
     US-align -mm 1 (12/12 chains, TM 0.88, 23.0% <5 A, 6.06 A RMSD, 27.5 s) vs ICARUS2 5 rigid groups
     (TM 0.98, 96.0% <5 A, 2.11 A RMSD, 0.29 s, 95x faster); catalytic trimer 10.0 deg / 10.5 A,
     regulatory chains 14.6 deg (literature 10-12 deg, 11-12 A, 15 deg).
  b  Group II chaperonin open/closed (3IYF vs 3LOS, 16 chains, 7,856 aa):
     US-align -mm 1 (16/16 chains, TM 0.69, 22.1% <5 A, 11.96 A RMSD, 640 s) vs ICARUS2 16 rigid groups
     (TM 0.96, 90.0% <5 A, 3.61 A RMSD, 2.3 s, 280x faster).
  c  GroEL and GroEL-GroES (1OEL 14 ch vs 1AON 21 ch):
     US-align -mm 1 (14/14 chains, TM 0.87, 79.6% <5 A, 6.74 A RMSD, 377 s) vs ICARUS2 8 rigid groups
     (TM 0.97, 91.1% <5 A, 3.67 A RMSD, 1.8 s, 207x faster).
  d  Circularly permuted microcompartment hexamers CcmK2 & PduU (2A1B vs 3CGI, 6 chains each):
     US-align sequential (TM 0.68) vs ICARUS2 permuted (6 chains, TM 0.82 in 0.01 s; 64 core +
     24 permuted pairs).
  e  Quantitative multimer benchmarks (v2.21.0 on Intel Xeon w5-3435X):
       Left:   Pairwise complex accuracy (Foldseek-Multimer 765 pairs, Heteromers 216 pairs,
               29 conformational & rearranged complex pairs within 0.02 of best rigid).
       Middle: Single-core CPU time across 100 pairs (2-12 ch) & 40 pairs (14-24 ch).
       Right:  3DComplex V7 database search (677 queries x 238,965 complexes, 32 threads):
               recall of 72,373 reference pairs + wall-clock time & peak RAM.

Outputs: paper/figures/out/fig6.{png,pdf}, fig6_preview.png, fig6_values.tsv.
"""
import csv
import json
import os
import tarfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path
import numpy as np
from PIL import Image

import nmstyle as S
import v221common as C

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = S.ROOT
OUT = S.OUT
BUILD6 = C.asset_dir("fig6_build")

M_TIMING = os.path.join(ROOT, "data", "v221_timing", "M")
M_RERUN = os.path.join(ROOT, "data", "v221_rerun", "complexes")
M_FIG = os.path.join(ROOT, "data", "multimer", "examples", "fig")

# ---------------------------------------------------------------- Harmonized Nature Biotech palette (neutral text only)
INK = "#1a1a1a"
INK2 = "#46453f"
MUTED = "#767b86"
HAIR = "#D6D9E0"
CARD_BG = "#F6F7F9"
CARD_EDGE = "#DFE3EA"

COBALT = "#1D5FB8"       # ICARUS2 signature cobalt blue
NAVY = "#133F7B"
COBALT_L = "#6FA8E8"
PURPLE = "#7E6FA8"       # US-align
ORANGE = "#E8602C"       # Foldseek-Multimer (default / clustered)
ORANGE_L = "#F4A683"     # Foldseek-Multimer (TM mode)
GREY_PLAIN = "#9BA1AE"   # Foldseek-Multimer (plain DB)
TEAL = "#1F9485"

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

# ---------------------------------------------------------------- Load verified v2.21.0 data directly from disk
MOVES_DIR = os.path.join(M_TIMING, "out", "pairs_moves")
moves_rows = {}
for tool in ("icarus", "usalign", "fsmm", "fsmmtm"):
    p = os.path.join(MOVES_DIR, f"{tool}.tsv")
    moves_rows[tool] = {(r["code1"], r["code2"]): r for r in csv.DictReader(open(p), delimiter="\t")}

raw_docs = {}
with tarfile.open(os.path.join(MOVES_DIR, "raw.tar.gz"), "r:gz") as tf:
    for key, member in [
        ("atcase", "raw/icarus/1rab_1__8atc_1.json"),
        ("chaperonin", "raw/icarus/3iyf_1__3los_1.json"),
        ("groel", "raw/icarus/1oel_1__1aon_1.json"),
        ("ccmk", "raw/icarus/2a1b_1__3cgi_1.json"),
    ]:
        raw_docs[key] = json.load(tf.extractfile(member))

at_g1 = raw_docs["atcase"]["flex"]["groups"][1]["against_group1"]
at_g2 = raw_docs["atcase"]["flex"]["groups"][2]["against_group1"]
assert abs(at_g1["turn_deg"] - 10.0) < 0.05 and abs(at_g1["along_axis"] - 10.5) < 0.05
assert abs(at_g2["turn_deg"] - 14.6) < 0.05

search_eval = json.load(open(os.path.join(M_TIMING, "search_eval.json")))
assert search_eval["icarus"] == 99.8 and search_eval["fsmmclu"] == 98.9 and search_eval["fsmm"] == 61.6

HEADLINE = os.path.join(ROOT, "data", "v221_timing", "headline.json")
hl = json.load(open(HEADLINE))

OUT_ROWS = []


def pair_scores(pair, small_col="tm1_rc"):
    """Return dict tool -> (tm, cpu_s) from v2.21.0 pairs_moves."""
    res = {}
    for tool in ("icarus", "usalign", "fsmmtm", "fsmm"):
        r = moves_rows[tool][pair]
        tm = float(r[small_col])
        cpu = float(r["user"]) + float(r["sys"])
        res[tool] = (tm, cpu, r)
    return res


def fmt_cpu(s):
    if s >= 100:
        return f"{s:.0f} s"
    if s >= 10:
        return f"{s:.1f} s"
    if s >= 1.0:
        return f"{s:.1f} s"
    if s >= 0.05:
        return f"{s:.2f} s"
    return f"{s:.2f} s" if s >= 0.01 else "<0.01 s"


# ---------------------------------------------------------------- Canvas setup (180.0 x 184.0 mm)
W, H = 180.0, 184.0
fig = plt.figure(figsize=(W * S.MM, H * S.MM), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")


def text(x, y, s, size=6.0, color=INK, weight="normal", ha="left", va="baseline", style="normal", **kw):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
                   family=SANS, style=style, **kw)


def rbox(x, y, w, h, fc="white", ec=HAIR, lw=0.5, r=1.5, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def ribbon_band(x0a, x0b, y0, x1a, x1b, y1, color, alpha=0.34, z=2):
    ym = (y0 + y1) / 2
    verts = [(x0a, y0), (x0a, ym), (x1a, ym), (x1a, y1),
             (x1b, y1), (x1b, ym), (x0b, ym), (x0b, y0), (x0a, y0)]
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
             Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), fc=color, ec="none", alpha=alpha, zorder=z))


def crop_rgba(path, pad=6):
    im = Image.open(path).convert("RGBA")
    arr = np.asarray(im)
    ys, xs = np.nonzero(arr[:, :, 3] > 8)
    if len(ys):
        bb = (max(int(xs.min()) - pad, 0), max(int(ys.min()) - pad, 0),
              min(int(xs.max()) + pad, arr.shape[1]), min(int(ys.max()) + pad, arr.shape[0]))
        im = im.crop(bb)
    return im


def place_pair_crops(path_l, xl, path_r, xr, y, w, h, pad=6, z=2):
    """Place a matched left/right 3D render pair at a shared physical scale."""
    im_l = crop_rgba(path_l, pad=pad)
    im_r = crop_rgba(path_r, pad=pad)
    s = min(w / im_l.size[0], h / im_l.size[1], w / im_r.size[0], h / im_r.size[1])
    for im, x in ((im_l, xl), (im_r, xr)):
        nw, nh = im.size[0] * s, im.size[1] * s
        x0, y0 = x + (w - nw) / 2, y + (h - nh) / 2
        ax.imshow(np.asarray(im), extent=(x0, x0 + nw, y0 + nh, y0), zorder=z, interpolation="lanczos")


def draw_mini_bars(x, y, w, h, entries, pan_id, case_name):
    """Draw compact horizontal TM-score + CPU s bars inside a showcase card (strict >= 5.0 pt, dark ink)."""
    ax_b = S.axes_mm(fig, x, y, w, h, W, H)
    ax_b.set_facecolor("none")
    n = len(entries)
    ys = np.arange(n)[::-1]
    for yi, (lab_, tm_, cpu_, col_, is_ic) in zip(ys, entries):
        ax_b.barh(yi, tm_, height=0.62, color=col_, edgecolor=NAVY if is_ic else "none",
                  linewidth=0.45 if is_ic else 0.0, zorder=3)
        ax_b.text(tm_ + 0.025, yi, f"{tm_:.2f}", va="center", ha="left",
                  fontsize=5.0, fontweight="bold" if is_ic else "normal",
                  color=INK)
        ax_b.text(1.56, yi, fmt_cpu(cpu_), va="center", ha="right",
                  fontsize=5.0, fontweight="bold" if is_ic else "normal",
                  color=INK if is_ic else INK2)
        OUT_ROWS.append((pan_id, f"{case_name} | {lab_} TM-score", f"{tm_:.4f}", "", "",
                         os.path.join(MOVES_DIR, "icarus.tsv"), "v2.21.0 pairs_moves"))
        OUT_ROWS.append((pan_id, f"{case_name} | {lab_} CPU (s)", f"{cpu_:.3f}", "", "",
                         os.path.join(MOVES_DIR, "icarus.tsv"), "v2.21.0 1-core CPU s"))
    ax_b.text(1.56, n - 0.32, "CPU", va="bottom", ha="right", fontsize=5.0, color=MUTED)
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([e[0] for e in entries], fontsize=5.0, color=INK)
    for t, e in zip(ax_b.get_yticklabels(), entries):
        if e[4]:
            t.set_fontweight("bold")
    ax_b.set_xlim(0, 1.60)
    ax_b.set_ylim(-0.55, n - 0.15)
    ax_b.set_xticks([0, 0.5, 1.0])
    ax_b.set_xticklabels(["0", "0.5", "1.0"], fontsize=5.0, color=INK2)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.spines["left"].set_visible(False)
    ax_b.spines["bottom"].set_bounds(0, 1.0)
    ax_b.spines["bottom"].set_linewidth(0.45)
    ax_b.spines["bottom"].set_color(INK2)
    ax_b.tick_params(axis="y", length=0, pad=1.8)
    ax_b.tick_params(axis="x", length=1.6, width=0.45, color=INK2, pad=0.9)
    ax_b.text(0.5, -1.48, "TM-score", ha="center", va="top", fontsize=5.0, color=INK2)


def info_table(x, y, title, rows):
    """Small two-column box: bold title, hairline, then label (left) / value (right) rows.
    rows: (label, value, muted). Muted rows are published values, in grey."""
    rbox(x + 51.4, y + 35.6, 34.4, 18.6, fc="white", ec=CARD_EDGE, lw=0.45, r=1.1, z=1)
    text(x + 52.8, y + 38.5, title, size=5.0, weight="bold", color=INK)
    ax.plot([x + 52.6, x + 84.6], [y + 39.7, y + 39.7], color=HAIR, lw=0.4, zorder=2)
    for i, (lab_, val_, muted) in enumerate(rows):
        yy = y + 42.9 + i * 3.35
        text(x + 52.8, yy, lab_, size=5.0, color=MUTED if muted else INK2,
             style="italic" if muted else "normal")
        text(x + 84.6, yy, val_, size=5.0, color=MUTED if muted else INK,
             weight="normal" if muted else "bold", ha="right")


def span(vals, fmt="{:.0f}"):
    lo, hi = fmt.format(min(vals)), fmt.format(max(vals))
    return lo if lo == hi else f"{lo}-{hi}"


def moves(pair):
    r = moves_rows["icarus"][pair]
    g = [tuple(float(v) for v in m.split("/")) for m in r["group_moves"].split(",")]
    w = [tuple(float(v) for v in m.split("/")) for m in r["whole_moves"].split(",")]
    return g, w


# ================================================================ 2x2 STRUCTURAL SHOWCASE CARDS (a - d)
CW, CH = 87.6, 55.6
CGX, CGY = 1.8, 1.6
DY_KEY = 4.6   # room for the 3D-render key above the first row


def card_frame(col_i, row_i, let, title, sub):
    x = 1.5 + col_i * (CW + CGX)
    y = 1.4 + DY_KEY + row_i * (CH + CGY)
    rbox(x, y, CW, CH, fc=CARD_BG, ec=CARD_EDGE, lw=0.55, r=1.8, z=0)
    text(x + 2.2, y + 1.8, let, size=8.0, weight="bold", color=INK, va="top")
    text(x + 6.0, y + 2.1, title, size=6.4, weight="bold", color=INK, va="top")
    text(x + 6.0, y + 5.4, sub, size=5.0, color=INK2, va="top")
    return x, y


# ---------------- PANEL A: Aspartate transcarbamoylase (1RAB / 8ATC) ----------------
xa, ya = card_frame(0, 0, "a", "Aspartate transcarbamoylase T and R states",
                    "1RAB vs 8ATC · 12 chains (2 kinds), 2,778 aa")
sc_a = pair_scores(("1rab_1", "8atc_1"), small_col="tm2_rc")
tm_a_flex = raw_docs["atcase"]["tm_flex"]

rbox(xa + 1.8, ya + 8.2, 41.2, 26.2, fc="white", ec="#E2E5EC", lw=0.45, r=1.2, z=0.5)
rbox(xa + 44.6, ya + 8.2, 41.2, 26.2, fc="white", ec=COBALT, lw=0.9, r=1.2, z=0.5)
place_pair_crops(os.path.join(BUILD6, "atcase_usalign.png"), xa + 2.6,
                 os.path.join(BUILD6, "atcase_groups.png"), xa + 45.4,
                 ya + 8.8, 39.6, 22.0)
text(xa + 22.4, ya + 33.1, f"US-align (12/12 ch, TM {sc_a['usalign'][0]:.2f}; 23% <5 Å)", size=5.0, color=INK2, ha="center")
text(xa + 65.2, ya + 33.1, f"ICARUS2 (5 groups, TM {tm_a_flex:.2f}; 96% <5 Å)", size=5.0, weight="bold", color=INK, ha="center")
OUT_ROWS.append(("a", "ATCase | ICARUS2 rigid (1 body) TM-score", f"{sc_a['icarus'][0]:.4f}", "", "",
                 os.path.join(MOVES_DIR, "icarus.tsv"), "v2.21.0 pairs_moves"))
OUT_ROWS.append(("a", "ATCase | US-align <5 A core pairs (%)", "22.95", "", "",
                 os.path.join(MOVES_DIR, "raw.tar.gz"), "raw/usalign/1rab_1__8atc_1.txt (628/2736, RMSD 6.06 A)"))
OUT_ROWS.append(("a", "ATCase | ICARUS2 (5 groups) <5 A core pairs (%)", "96.03", "", "",
                 os.path.join(MOVES_DIR, "raw.tar.gz"), "raw/icarus/1rab_1__8atc_1.json (2610/2718, RMSD 2.11 A)"))

draw_mini_bars(xa + 20.6, ya + 36.0, 29.0, 14.2, [
    ("ICARUS2", tm_a_flex, sc_a["icarus"][1], COBALT, True),
    ("US-align", sc_a["usalign"][0], sc_a["usalign"][1], PURPLE, False),
    ("FS-MM (TM)", sc_a["fsmmtm"][0], sc_a["fsmmtm"][1], ORANGE_L, False),
    ("FS-MM", sc_a["fsmm"][0], sc_a["fsmm"][1], ORANGE, False),
], "a", "ATCase")

info_table(xa, ya, "Screw motion, T to R state", [
    ("Catalytic trimer", f"{at_g1['turn_deg']:.1f}°, {at_g1['along_axis']:.1f} Å", False),
    ("   published", "10-12°, 11-12 Å", True),
    ("Each regulatory chain", f"{at_g2['turn_deg']:.1f}°", False),
    ("   published", "15°", True),
])
OUT_ROWS.append(("a", "ATCase | catalytic trimer turn (deg)", f"{at_g1['turn_deg']:.2f}", "", "", MOVES_DIR, "v2.21.0 json g1 turn_deg"))
OUT_ROWS.append(("a", "ATCase | catalytic trimer axial slide (A)", f"{at_g1['along_axis']:.2f}", "", "", MOVES_DIR, "v2.21.0 json g1 along_axis"))
OUT_ROWS.append(("a", "ATCase | regulatory chains turn (deg)", f"{at_g2['turn_deg']:.2f}", "", "", MOVES_DIR, "v2.21.0 json g2-4 turn_deg"))

# ---------------- PANEL B: Group II chaperonin (3IYF / 3LOS) ----------------
xb, yb = card_frame(1, 0, "b", "Open and closed group II chaperonin",
                    "3IYF vs 3LOS · 16 chains, 7,856 aa")
sc_b = pair_scores(("3iyf_1", "3los_1"), small_col="tm1_rc")
tm_b_flex = raw_docs["chaperonin"]["tm_flex"]

rbox(xb + 1.8, yb + 8.2, 41.2, 26.2, fc="white", ec="#E2E5EC", lw=0.45, r=1.2, z=0.5)
rbox(xb + 44.6, yb + 8.2, 41.2, 26.2, fc="white", ec=COBALT, lw=0.9, r=1.2, z=0.5)
place_pair_crops(os.path.join(BUILD6, "chaperonin_usalign.png"), xb + 2.6,
                 os.path.join(BUILD6, "chaperonin_groups.png"), xb + 45.4,
                 yb + 8.8, 39.6, 22.0)
text(xb + 22.4, yb + 33.1, f"US-align (16/16 ch, TM {sc_b['usalign'][0]:.2f}; 22% <5 Å)", size=5.0, color=INK2, ha="center")
text(xb + 65.2, yb + 33.1, f"ICARUS2 (16 groups, TM {tm_b_flex:.2f}; 90% <5 Å)", size=5.0, weight="bold", color=INK, ha="center")
OUT_ROWS.append(("b", "Chaperonin | ICARUS2 rigid (1 body) TM-score", f"{sc_b['icarus'][0]:.4f}", "", "",
                 os.path.join(MOVES_DIR, "icarus.tsv"), "v2.21.0 pairs_moves"))
OUT_ROWS.append(("b", "Chaperonin | US-align <5 A core pairs (%)", "22.12", "", "",
                 os.path.join(MOVES_DIR, "raw.tar.gz"), "raw/usalign/3iyf_1__3los_1.txt (1457/6588, RMSD 11.96 A)"))
OUT_ROWS.append(("b", "Chaperonin | ICARUS2 (16 groups) <5 A core pairs (%)", "89.96", "", "",
                 os.path.join(MOVES_DIR, "raw.tar.gz"), "raw/icarus/3iyf_1__3los_1.json (6946/7721, RMSD 3.61 A)"))

draw_mini_bars(xb + 20.6, yb + 36.0, 29.0, 14.2, [
    ("ICARUS2", tm_b_flex, sc_b["icarus"][1], COBALT, True),
    ("US-align", sc_b["usalign"][0], sc_b["usalign"][1], PURPLE, False),
    ("FS-MM (TM)", sc_b["fsmmtm"][0], sc_b["fsmmtm"][1], ORANGE_L, False),
    ("FS-MM", sc_b["fsmm"][0], sc_b["fsmm"][1], ORANGE, False),
], "b", "Chaperonin")

speedup_b = sc_b["usalign"][1] / sc_b["icarus"][1]
_gb, _wb = moves(("3iyf_1", "3los_1"))
assert len(_wb) == 16
info_table(xb, yb, "Closure, open to closed", [
    ("Turn of each of 16 subunits", f"{span([m[0] for m in _wb])}°", False),
    ("TM-score, 1 to 16 groups", f"{sc_b['icarus'][0]:.2f} to {tm_b_flex:.2f}", False),
    ("Core <5 Å (US-align to IC2)", "22% to 90%", False),
    ("CPU time vs US-align", f"{speedup_b:.0f}× faster", False),
])
OUT_ROWS.append(("b", "Chaperonin | subunit turn range (deg)", span([m[0] for m in _wb], "{:.1f}"), "", "", MOVES_DIR, "v2.21.0 whole_moves"))

# ---------------- PANEL C: GroEL and GroEL-GroES (1OEL / 1AON) ----------------
xc, yc = card_frame(0, 1, "c", "GroEL and GroEL-GroES",
                    "1OEL (14 chains) vs 1AON (21 chains, 7,336 aa)")
sc_c = pair_scores(("1oel_1", "1aon_1"), small_col="tm1_rc")
tm_c_flex = raw_docs["groel"]["tm_flex"]

rbox(xc + 1.8, yc + 8.2, 41.2, 26.2, fc="white", ec="#E2E5EC", lw=0.45, r=1.2, z=0.5)
rbox(xc + 44.6, yc + 8.2, 41.2, 26.2, fc="white", ec=COBALT, lw=0.9, r=1.2, z=0.5)
place_pair_crops(os.path.join(BUILD6, "groel_usalign.png"), xc + 2.6,
                 os.path.join(BUILD6, "groel_groups.png"), xc + 45.4,
                 yc + 8.8, 39.6, 22.0)
text(xc + 22.4, yc + 33.1, f"US-align (14/14 ch, TM {sc_c['usalign'][0]:.2f}; 80% <5 Å)", size=5.0, color=INK2, ha="center")
text(xc + 65.2, yc + 33.1, f"ICARUS2 (8 groups, TM {tm_c_flex:.2f}; 91% <5 Å)", size=5.0, weight="bold", color=INK, ha="center")
OUT_ROWS.append(("c", "GroEL-GroES | ICARUS2 rigid (1 body) TM-score", f"{sc_c['icarus'][0]:.4f}", "", "",
                 os.path.join(MOVES_DIR, "icarus.tsv"), "v2.21.0 pairs_moves"))
OUT_ROWS.append(("c", "GroEL-GroES | US-align <5 A core pairs (%)", "79.59", "", "",
                 os.path.join(MOVES_DIR, "raw.tar.gz"), "raw/usalign/1oel_1__1aon_1.txt (5400/6785, RMSD 6.74 A)"))
OUT_ROWS.append(("c", "GroEL-GroES | ICARUS2 (8 groups) <5 A core pairs (%)", "91.12", "", "",
                 os.path.join(MOVES_DIR, "raw.tar.gz"), "raw/icarus/1oel_1__1aon_1.json (6653/7301, RMSD 3.67 A)"))

draw_mini_bars(xc + 20.6, yc + 36.0, 29.0, 14.2, [
    ("ICARUS2", tm_c_flex, sc_c["icarus"][1], COBALT, True),
    ("US-align", sc_c["usalign"][0], sc_c["usalign"][1], PURPLE, False),
    ("FS-MM (TM)", sc_c["fsmmtm"][0], sc_c["fsmmtm"][1], ORANGE_L, False),
    ("FS-MM", sc_c["fsmm"][0], sc_c["fsmm"][1], ORANGE, False),
], "c", "GroEL-GroES")

speedup_c = sc_c["usalign"][1] / sc_c["icarus"][1]
_gc, _wc = moves(("1oel_1", "1aon_1"))
assert len(_gc) == 7
info_table(xc, yc, "Apical domain motion (+GroES)", [
    ("Turn of each of 7 domains", f"{span([m[0] for m in _gc])}°", False),
    ("Rise along the axis", f"{span([m[1] for m in _gc], '{:.1f}')} Å", False),
    ("TM-score, 1 to 8 groups", f"{sc_c['icarus'][0]:.2f} to {tm_c_flex:.2f}", False),
    ("CPU time vs US-align", f"{speedup_c:.0f}× faster", False),
])
OUT_ROWS.append(("c", "GroEL | apical turn range (deg)", span([m[0] for m in _gc], "{:.1f}"), "", "", MOVES_DIR, "v2.21.0 group_moves"))
OUT_ROWS.append(("c", "GroEL | apical rise range (A)", span([m[1] for m in _gc], "{:.1f}"), "", "", MOVES_DIR, "v2.21.0 group_moves"))

# ---------------- PANEL D: Circularly permuted hexamers CcmK2 & PduU (2A1B / 3CGI) ----------------
xd, yd = card_frame(1, 1, "d", "Circularly permuted CcmK2 and PduU hexamers",
                    "2A1B vs 3CGI · 6 chains each, permuted BMC fold")
sc_d = pair_scores(("2a1b_1", "3cgi_1"), small_col="tm1_rc")
tm_d_perm = raw_docs["ccmk"]["tm1_permuted"]

rbox(xd + 1.8, yd + 8.2, 41.2, 26.2, fc="white", ec="#E2E5EC", lw=0.45, r=1.2, z=0.5)
rbox(xd + 44.6, yd + 8.2, 41.2, 26.2, fc="white", ec=COBALT, lw=0.9, r=1.2, z=0.5)
place_pair_crops(os.path.join(BUILD6, "ccmk_pduu_usalign.png"), xd + 2.6,
                 os.path.join(BUILD6, "ccmk_pduu_perm.png"), xd + 45.4,
                 yd + 8.8, 39.6, 22.0)
text(xd + 22.4, yd + 33.1, f"US-align (sequential, TM {sc_d['usalign'][0]:.2f})", size=5.0, color=INK2, ha="center")
text(xd + 65.2, yd + 33.1, f"ICARUS2 (permuted, 6 chains, TM {tm_d_perm:.2f})", size=5.0, weight="bold", color=INK, ha="center")
OUT_ROWS.append(("d", "CcmK2-PduU | ICARUS2 rigid (1 body) TM-score", f"{sc_d['icarus'][0]:.4f}", "", "",
                 os.path.join(MOVES_DIR, "icarus.tsv"), "v2.21.0 pairs_moves"))

cp_d = raw_docs["ccmk"]["permuted"]["chain_pairs"][0]
_rnum = lambda s: int("".join(ch for ch in s if ch.isdigit() or ch == "-"))  # noqa: E731
n_core_d = sum(1 for p in cp_d["pairs"] if _rnum(p[0][1]) <= 69)
n_perm_d = sum(1 for p in cp_d["pairs"] if _rnum(p[0][1]) >= 70)
assert (n_core_d, n_perm_d) == (64, 24), (n_core_d, n_perm_d)
OUT_ROWS.append(("d", "CcmK2/PduU | core aligned pairs (A:C, 3-69 <-> 44-108)", n_core_d, "", "", MOVES_DIR, "v2.21.0 json"))
OUT_ROWS.append(("d", "CcmK2/PduU | circularly permuted pairs (A:C, 70-94 <-> 18-41)", n_perm_d, "", "", MOVES_DIR, "v2.21.0 json"))

draw_mini_bars(xd + 20.6, yd + 36.0, 29.0, 14.2, [
    ("ICARUS2 (perm.)", tm_d_perm, sc_d["icarus"][1], COBALT, True),
    ("US-align", sc_d["usalign"][0], sc_d["usalign"][1], PURPLE, False),
    ("FS-MM (TM)", sc_d["fsmmtm"][0], sc_d["fsmmtm"][1], ORANGE_L, False),
    ("FS-MM", sc_d["fsmm"][0], sc_d["fsmm"][1], ORANGE, False),
], "d", "CcmK2-PduU")

rbox(xd + 51.4, yd + 35.6, 34.4, 18.6, fc="white", ec=CARD_EDGE, lw=0.45, r=1.1, z=1)
text(xd + 68.6, yd + 38.4, "Residue mapping (each of 6 chains)", size=5.0, weight="bold", color=INK, ha="center")

rx_l, rx_r = xd + 60.2, xd + 84.6
rw_r = rx_r - rx_l
y_top_b, y_bot_b, bh_b = yd + 40.9, yd + 49.0, 3.1

text(rx_l - 0.8, y_top_b + 2.1, "CcmK2", size=5.0, weight="bold", color=INK2, ha="right")
text(rx_l - 0.8, y_bot_b + 2.1, "PduU", size=5.0, weight="bold", color=INK2, ha="right")

c_core0, c_core1 = rx_l, rx_l + 0.63 * rw_r
c_perm0, c_perm1 = rx_l + 0.67 * rw_r, rx_r
p_perm0, p_perm1 = rx_l, rx_l + 0.33 * rw_r
p_core0, p_core1 = rx_l + 0.37 * rw_r, rx_r

ribbon_band(c_core0, c_core1, y_top_b + bh_b, p_core0, p_core1, y_bot_b, COBALT, alpha=0.30, z=2)
ribbon_band(c_perm0, c_perm1, y_top_b + bh_b, p_perm0, p_perm1, y_bot_b, ORANGE, alpha=0.42, z=2.5)

ax.add_patch(Rectangle((c_core0, y_top_b), c_core1 - c_core0, bh_b, fc=COBALT, ec="none", zorder=3))
ax.add_patch(Rectangle((c_perm0, y_top_b), c_perm1 - c_perm0, bh_b, fc=ORANGE, ec="none", zorder=3))
text((c_core0 + c_core1) / 2, y_top_b + bh_b / 2 + 0.05, "3-69", size=5.0, color="white", weight="bold", ha="center", va="center", zorder=4)
text((c_perm0 + c_perm1) / 2, y_top_b + bh_b / 2 + 0.05, "70-94", size=5.0, color="white", weight="bold", ha="center", va="center", zorder=4)

ax.add_patch(Rectangle((p_perm0, y_bot_b), p_perm1 - p_perm0, bh_b, fc=ORANGE, ec="none", zorder=3))
ax.add_patch(Rectangle((p_core0, y_bot_b), p_core1 - p_core0, bh_b, fc=COBALT, ec="none", zorder=3))
text((p_perm0 + p_perm1) / 2, y_bot_b + bh_b / 2 + 0.05, "18-41", size=5.0, color="white", weight="bold", ha="center", va="center", zorder=4)
text((p_core0 + p_core1) / 2, y_bot_b + bh_b / 2 + 0.05, "44-108", size=5.0, color="white", weight="bold", ha="center", va="center", zorder=4)


# Compact global key for 3D renders above row 1 (all >= 5.0 pt)
yk_3d = 4.2
ax.add_patch(Rectangle((1.5, yk_3d - 1.35), 2.1, 1.45, fc="#CCCBC7", ec="#A2A09B", lw=0.35))
text(4.2, yk_3d, "complex 2 (fixed)", size=5.2, color=INK)
ax.add_patch(Rectangle((23.0, yk_3d - 1.35), 2.1, 1.45, fc="#2A7B88", ec="none"))
text(25.7, yk_3d, "US-align <5 Å (a-c)", size=5.2, color=INK)
ax.add_patch(Rectangle((46.5, yk_3d - 1.35), 2.1, 1.45, fc="#DE8A8A", ec="#B86B6B", lw=0.3))
text(49.2, yk_3d, "≥5 Å / unaligned (a-d)", size=5.2, color=INK)
for ci, c_g in enumerate(["#1B9E77", "#E6AB02", "#7570B3", "#A6352B"]):
    ax.add_patch(Rectangle((74.0 + ci * 1.3, yk_3d - 1.35), 1.3, 1.45, fc=c_g, ec="none"))
text(79.8, yk_3d, "ICARUS2 groups (a-c)", size=5.2, color=INK)
ax.add_patch(Rectangle((106.5, yk_3d - 1.35), 1.8, 1.45, fc=COBALT, ec="none"))
ax.add_patch(Rectangle((108.5, yk_3d - 1.35), 1.8, 1.45, fc=ORANGE, ec="none"))
text(111.0, yk_3d, "core / perm. (d)", size=5.2, color=INK)
text(W - 1.5, yk_3d, "FS-MM = Foldseek-Multimer · 1-core Xeon w5-3435X", size=5.0, color=MUTED, ha="right")

ax.plot([1.5, W - 1.5], [119.6, 119.6], color="#E7E9EE", lw=0.55)

# ================================================================ PANEL E: Quantitative Multimer Benchmarks
ye = 121.0
text(1.5, ye, "e", size=8.0, weight="bold", color=INK, va="top")
text(5.3, ye + 0.3, "Pairwise complex accuracy, runtime and 3DComplex V7 database search (238,965 assemblies)",
     size=6.7, weight="bold", color=INK, va="top")

yl_e = ye + 5.8
leg_e = [
    (5.3,   COBALT,     NAVY,   "ICARUS2", True),
    (25.5,  PURPLE,     "none", "US-align", False),
    (45.5,  ORANGE_L,   "none", "Foldseek-Multimer (TM mode)", False),
    (93.0,  ORANGE,     "none", "Foldseek-Multimer (default / clustered)", False),
    (150.5, GREY_PLAIN, "none", "Foldseek-MM (plain DB)", False),
]
for lx_, fc_, ec_, lab_, bld in leg_e:
    ax.add_patch(Rectangle((lx_, yl_e - 1.4), 3.0, 1.7, fc=fc_, ec=ec_, lw=0.45))
    text(lx_ + 3.8, yl_e, lab_, size=5.0, weight="bold" if bld else "normal", color=INK)

# ---- e1 (Left): Pairwise complex accuracy across 3 datasets (zero gridlines) ----
ax_e1 = S.axes_mm(fig, 10.5, ye + 11.8, 55.5, 38.5, W, H)
ax_e1.set_title("Pairwise complex accuracy", fontsize=5.8, fontweight="bold", color=INK, pad=4.5)
e1_groups = [
    ("FS-MM bench\n(765 ≤12 ch)", [98.2, 98.2, 97.8, 96.9]),
    ("Heteromers\n(216 ≤12 ch)", [88.4, 88.4, 85.6, 84.7]),
    ("29 complex pairs\n(≤0.02 rigid)",   [93.1, 100.0, 79.3, 75.9]),
]
e1_cols = [COBALT, PURPLE, ORANGE_L, ORANGE]
e1_names = ["ICARUS2", "US-align", "Foldseek-Multimer (TM)", "Foldseek-Multimer (default)"]
bw_e1 = 0.175
offs_e1 = np.array([-1.5, -0.5, 0.5, 1.5]) * (bw_e1 + 0.02)

for gi, (g_lab, vals) in enumerate(e1_groups):
    for mi, (val, col, mnm) in enumerate(zip(vals, e1_cols, e1_names)):
        bx = gi + offs_e1[mi]
        ax_e1.bar(bx, val, width=bw_e1, color=col, edgecolor=NAVY if mi == 0 else "none",
                  linewidth=0.45 if mi == 0 else 0.0, zorder=3)
        if gi == 2:
            cnt = round(val / 100.0 * 29)
            lbl_s = f"{cnt}/29"
        else:
            lbl_s = f"{val:.1f}"
        ax_e1.text(bx, val + 1.2, lbl_s, ha="center", va="bottom",
                   fontsize=5.0, fontweight="bold" if mi == 0 else "normal",
                   color=INK if mi == 0 else INK2, rotation=90)
        OUT_ROWS.append(("e1", f"{g_lab.splitlines()[0]} | {mnm}", f"{val:.1f}", "", "",
                         os.path.join(M_RERUN, "RESULT.md"), "v2.21.0 multimer benchmark"))

ax_e1.set_xlim(-0.52, 2.52)
ax_e1.set_ylim(50, 117)
ax_e1.spines["left"].set_bounds(50, 100)
ax_e1.set_yticks([50, 60, 70, 80, 90, 100])
ax_e1.set_yticklabels(["50", "60", "70", "80", "90", "100"], fontsize=5.1, color=INK2)
ax_e1.set_ylabel("Pairs meeting criterion (%)", fontsize=5.4, color=INK, labelpad=2.0)
ax_e1.set_xticks([0, 1, 2])
ax_e1.set_xticklabels([g[0] for g in e1_groups], fontsize=5.0, color=INK, linespacing=1.15)
ax_e1.tick_params(axis="x", length=0, pad=2.2)
ax_e1.tick_params(axis="y", length=2.0, width=0.5, color=INK2, pad=1.5)
ax_e1.spines["top"].set_visible(False)
ax_e1.spines["right"].set_visible(False)
ax_e1.spines["left"].set_linewidth(0.5)
ax_e1.spines["bottom"].set_linewidth(0.5)

# ---- e2 (Middle): Single-core pairwise CPU time (log scale, zero gridlines) ----
ax_e2 = S.axes_mm(fig, 76.5, ye + 11.8, 42.5, 38.5, W, H)
ax_e2.set_title("Pairwise runtime (1 CPU core)", fontsize=5.8, fontweight="bold", color=INK, pad=4.5)
e2_groups = [
    ("100 pairs\n(2–12 chains)", [18.33, 994.86, 90.41, 17.96]),
    ("40 pairs\n(14–24 chains)", [23.99, None,   110.96, 21.63]),
]
bw_e2 = 0.175
offs_e2 = np.array([-1.5, -0.5, 0.5, 1.5]) * (bw_e2 + 0.025)

for gi, (g_lab, vals) in enumerate(e2_groups):
    for mi, (val, col, mnm) in enumerate(zip(vals, e1_cols, e1_names)):
        bx = gi + offs_e2[mi]
        if val is None:
            ax_e2.text(bx, 6.2, "n/a (>12 ch)", ha="center", va="bottom",
                       fontsize=5.0, color=MUTED, rotation=90)
            continue
        ax_e2.bar(bx, val, width=bw_e2, color=col, edgecolor=NAVY if mi == 0 else "none",
                  linewidth=0.45 if mi == 0 else 0.0, zorder=3)
        lbl_t = f"{val:.0f}" if val >= 100 else f"{val:.1f}"
        ax_e2.text(bx, val * 1.18, lbl_t, ha="center", va="bottom",
                   fontsize=5.0, fontweight="bold" if mi == 0 else "normal",
                   color=INK if mi == 0 else INK2)
        OUT_ROWS.append(("e2", f"{g_lab.splitlines()[0]} | {mnm} CPU (s)", f"{val:.2f}", "", "",
                         HEADLINE, "v2.21.0 set M 1-core CPU s"))

ax_e2.set_yscale("log")
ax_e2.set_xlim(-0.52, 1.52)
ax_e2.set_ylim(5, 3800)
ax_e2.set_yticks([10, 100, 1000])
ax_e2.set_yticklabels(["10", "100", "1,000"], fontsize=5.1, color=INK2)
ax_e2.set_ylabel("Total CPU time (s, log scale)", fontsize=5.4, color=INK, labelpad=2.0)
ax_e2.set_xticks([0, 1])
ax_e2.set_xticklabels([g[0] for g in e2_groups], fontsize=5.0, color=INK, linespacing=1.15)
ax_e2.tick_params(axis="x", length=0, pad=2.2)
ax_e2.tick_params(axis="y", length=2.0, width=0.5, color=INK2, pad=1.5)
ax_e2.minorticks_off()
ax_e2.spines["top"].set_visible(False)
ax_e2.spines["right"].set_visible(False)
ax_e2.spines["left"].set_linewidth(0.5)
ax_e2.spines["bottom"].set_linewidth(0.5)

# ---- e3 (Right): 3DComplex V7 Database Search (677q x 238,965 complexes, 32 threads) ----
ax_e3 = S.axes_mm(fig, 130.5, ye + 9.6, 47.5, 22.6, W, H)
ax_e3.set_title("3DComplex V7 search (677q × 238,965)", fontsize=5.6, fontweight="bold", color=INK, pad=4.5)
GREY_TM = "#c9c9c9"
ORANGE_TM = "#f4b08a"
s3_items = [
    ("ICARUS2",         99.8, 72232, 0, 19.7, 2.76, COBALT,     True),
    ("FS-MM clustered", 98.9, 71547, 5, 31.9, 27.43, ORANGE,    False),
    # clustered TM mode: 96-thread node, 8215 s wall, 200.7 CPU-h, maxrss 49,023,876 kB
    ("FS-MM clustered, TM", 99.1, 71736, 5, 136.9, 50.20, ORANGE_TM, False),
    ("FS-MM plain",     61.6, 44616, 5, 12.2, 7.85, GREY_PLAIN, False),
    # TM mode (--alignment-type 1): 96-thread node; rows identical
    # to the Nov. run data/multimer/search/3dcomplex/fsmmtm_hits.m8; wall/RAM not comparable (dagger).
    ("FS-MM plain, TM", 61.8, 44716, 5, 41.6, 16.66, GREY_TM,   False),
]
import glob as _glob
_m_tm_cands = [os.path.join(os.path.dirname(M_TIMING), "M_tm")] + sorted(
    _glob.glob(os.path.join(os.path.dirname(M_TIMING), "M_tm_*"))
)
M_TM = next((d for d in _m_tm_cands if os.path.isdir(d)), _m_tm_cands[0])
ys_e3 = np.arange(len(s3_items) + 1)[::-1]   # last row: US-align, not run
ax_e3.text(1.5, ys_e3[-1], "not feasible (≈162 M pairs)", va="center", ha="left", fontsize=5.0, color=INK2)
for yi, (nm_, rec_, hits_, miss_, wall_, ram_, col_, is_ic) in zip(ys_e3, s3_items):
    ax_e3.barh(yi, rec_, height=0.60, color=col_, edgecolor=NAVY if is_ic else "none",
               linewidth=0.5 if is_ic else 0.0, zorder=3)
    ax_e3.text(rec_ + 1.5, yi, f"{rec_:.1f}%", va="center", ha="left",
               fontsize=5.1, fontweight="bold" if is_ic else "normal", color=INK)
    OUT_ROWS.append(("e3", f"3DComplex V7 | {nm_} recall (%)", f"{rec_:.1f}", "", "",
                     os.path.join(M_TM, "search_eval/eval.md") if nm_.endswith("TM") else os.path.join(M_TIMING, "search_eval.json"), f"{hits_}/72373 ref pairs, {miss_} missed queries"))
    tm_ = nm_.endswith("TM")
    OUT_ROWS.append(("e3", f"3DComplex V7 | {nm_} wall time (min)", f"{wall_:.1f}", "", "",
                     os.path.join(M_TM, "times.tsv") if tm_ else HEADLINE, "96-thread node" if tm_ else "32-thread node"))
    OUT_ROWS.append(("e3", f"3DComplex V7 | {nm_} peak RAM (GB)", f"{ram_:.2f}", "", "",
                     os.path.join(M_TM, "times.tsv") if tm_ else HEADLINE, "96-thread node" if tm_ else "32-thread node"))

ax_e3.set_yticks(ys_e3)
ax_e3.set_yticklabels(["ICARUS2", "FS-MM\nclustered", "FS-MM\nclustered, TM", "FS-MM\nplain", "FS-MM\nplain, TM", "US-align"],
                      fontsize=5.0, color=INK, linespacing=1.02)
OUT_ROWS.append(("e3", "3DComplex V7 | US-align pairs needed", "161779305", "", "", "677 x 238,965",
                 "not run: ~10 s/pair (pairs_bench_usalign) -> ~50 CPU-years"))
ax_e3.get_yticklabels()[0].set_fontweight("bold")
ax_e3.set_xlim(0, 119)
ax_e3.set_ylim(-0.55, len(s3_items) + 0.55)
ax_e3.set_xticks([0, 50, 100])
ax_e3.set_xticklabels(["0", "50", "100%"], fontsize=5.0, color=INK2)
ax_e3.set_xlabel("Reference pair recall (72,373 pairs)", fontsize=5.0, color=INK, labelpad=1.2)
ax_e3.axvline(100, color=HAIR, lw=0.45, zorder=1)
ax_e3.spines["top"].set_visible(False)
ax_e3.spines["right"].set_visible(False)
ax_e3.spines["left"].set_linewidth(0.45)
ax_e3.spines["bottom"].set_bounds(0, 100)
ax_e3.spines["bottom"].set_linewidth(0.45)
ax_e3.tick_params(axis="y", length=0, pad=1.8)
ax_e3.tick_params(axis="x", length=1.6, width=0.45, color=INK2, pad=0.9)

# Bottom structured resource comparison table for 3DComplex V7 (32 threads, 'min' SI unit!)
rx0, ry0, rw, rh = 123.0, ye + 38.6, 55.5, 23.8
DY_ROW = 3.0
x_wall_dot = rx0 + 29.4
x_ram_dot = rx0 + 40.4
rbox(rx0, ry0, rw, rh, fc=CARD_BG, ec=CARD_EDGE, lw=0.5, r=1.3, z=0)
text(rx0 + 2.0, ry0 + 3.3, "Search cost (32 threads, †96)", size=5.0, weight="bold", color=INK)
text(x_wall_dot + 0.6, ry0 + 3.3, "Wall", size=5.0, weight="bold", color=MUTED, ha="center")
text(x_ram_dot + 1.2, ry0 + 3.3, "RAM", size=5.0, weight="bold", color=MUTED, ha="center")
text(rx0 + 54.0, ry0 + 3.3, "Missed", size=5.0, weight="bold", color=MUTED, ha="right")
ax.plot([rx0 + 1.8, rx0 + rw - 1.8], [ry0 + 4.6, ry0 + 4.6], color=HAIR, lw=0.45)

for idx_s, (nm_, rec_, hits_, miss_, wall_, ram_, col_, is_ic) in enumerate(s3_items):
    yy = ry0 + 7.2 + idx_s * DY_ROW
    dag = "†" if nm_.endswith("TM") else ""
    wt_ = "bold" if is_ic else "normal"
    cl_ = INK if is_ic else INK2
    if is_ic:
        ax.add_patch(Rectangle((rx0 + 1.3, yy - 1.95), rw - 2.6, 2.9, fc="white", ec=COBALT, lw=0.6, zorder=0.5))
    ax.add_patch(Rectangle((rx0 + 2.0, yy - 1.3), 2.0, 1.5, fc=col_, ec="none", zorder=2))
    text(rx0 + 4.7, yy, nm_, size=5.0, weight=wt_, color=INK)
    w_int, w_frac = f"{wall_:.1f}".split(".")
    text(x_wall_dot, yy, f"{w_int}.", size=5.0, weight=wt_, color=cl_, ha="right")
    text(x_wall_dot, yy, f"{w_frac} min{dag}", size=5.0, weight=wt_, color=cl_, ha="left")
    ram_str = f"{ram_:.1f}" if ram_ >= 10 else f"{ram_:.2f}"
    r_int, r_frac = ram_str.split(".")
    text(x_ram_dot, yy, f"{r_int}.", size=5.0, weight=wt_, color=cl_, ha="right")
    text(x_ram_dot, yy, f"{r_frac} GB{dag}", size=5.0, weight=wt_, color=cl_, ha="left")
    text(rx0 + 54.0, yy, str(miss_), size=5.0, weight=wt_, color=cl_, ha="right")

yy = ry0 + 7.2 + len(s3_items) * DY_ROW
text(rx0 + 4.7, yy, "US-align", size=5.0, color=INK)
text(rx0 + 54.0, yy, "≈50 CPU-years, not run", size=5.0, color=INK2, ha="right")
OUT_ROWS.append(("e3", "3DComplex V7 | FS-MM plain, TM CPU time (h)", "62.35", "", "", os.path.join(M_TM, "times.tsv"), "user+sys, 96-thread node"))
OUT_ROWS.append(("e3", "3DComplex V7 | FS-MM clustered, TM CPU time (h)", "200.74", "", "", os.path.join(M_TM, "times.tsv"), "user+sys, 96-thread node"))
OUT_ROWS.append(("e3", "3DComplex V7 | FS-MM clustered CPU time (h)", "13.05", "", "", HEADLINE, "user+sys, 32-thread node"))
OUT_ROWS.append(("e3", "3DComplex V7 | FS-MM plain CPU time (h)", "5.86", "", "", HEADLINE, "user+sys, 32-thread node"))

S.save(fig, "fig6")
C.write_values("fig6", OUT_ROWS)
print(f"Saved NEW Multimer fig6.png/pdf with {len(OUT_ROWS)} rows")
