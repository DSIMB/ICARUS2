#!/usr/bin/env python3
"""Main Figure 4 (Wave 4 Nature Biotechnology polish): E-values, single-core CPU speed, GPU & multi-node scaling.

All values read directly from v2.21.0 + Batch 5 + Wave 4 primary files:
  a  Observed / expected false positives at nominal E-value thresholds (log scale 10^-3..320 + broken 0 strip):
     - PDB-2025: data/v221_rerun/evalues_older/partA.tsv (v2.21.0) & report/values/evalues.tsv
     - AlphaFold 99k: report/values/evalues_v221.tsv (v2.21.0, 200q x 99,204) & report/values/evalues.tsv
     - SCOP40: data/v221_rerun/evalues_older/scop40.tsv (ICARUS2 v2.21.0), reseek_scop40.tsv (Reseek v3.01 Wave 4),
       and report/values/evalues.tsv (Foldseek)
  b  Pairwise alignment speed, CPU only (1 core):
     data/v221_timing/TIMINGS_V221.md set J (median wall-clock ms per pair, 1 core, Intel Xeon w5-3435X)
  c  GPU acceleration (1 H100, 24 physical cores, 48 threads via 2x SMT):
     data/v221_timing/TIMINGS_V221.md GPU section (q5 x SCOPe40, 56,055 pairs)
  d  Multi-node scaling (1-4 HPC nodes, 4 H100 GPUs each):
     data/v221_timing/TIMINGS_V221.md GPU section (q400 x SCOPe40, 4,484,400 pairs)
"""
import csv
import json
import os

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import nmstyle as S
import v221common as C

R = S.ROOT
W, H = 180.0, 128.0
fig = S.figure(W, H)
ROWS = []

P_EV221 = os.path.join(R, "report", "values", "evalues_v221.tsv")
P_EV = os.path.join(R, "report", "values", "evalues.tsv")
P_PARTA = os.path.join(R, "data", "v221_rerun", "evalues_older", "partA.tsv")
P_SCOP = os.path.join(R, "data", "v221_rerun", "evalues_older", "scop40.tsv")
P_RS_SCOP = os.path.join(R, "data", "v221_rerun", "evalues_older", "reseek_scop40.tsv")
P_IND_A = os.path.join(R, "research", "evalue", "results", "independent_A.md")
P_IND_B = os.path.join(R, "research", "evalue", "results", "independent_B.md")
P_SCOP_REP = os.path.join(R, "data", "evalue", "scop40", "report.md")
P_TIME = os.path.join(R, "data", "v221_timing", "TIMINGS_V221.md")
P_GPU_OPT = os.path.join(R, "data", "v221_timing", "gpu_jz", "gpu.json")

IC_DARK = "#15437c"
IC_MAIN = S.ICARUS
IC_LITE = "#89b9f0"
G_DARK = "#4f4e49"
G_MID = "#7e7c76"
G_LITE = "#bdbab3"


def tsv(path):
    with open(path) as f:
        return list(csv.DictReader((l for l in f if not l.startswith("#")), delimiter="\t"))


def md_table(heading):
    lines = open(P_TIME).read().split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("#") and heading in l)
    out = []
    for l in lines[i + 1:]:
        if l.startswith("#"):
            break
        if l.startswith("|") and not set(l) <= set("|-: "):
            out.append([c.strip() for c in l.strip().strip("|").split("|")])
        elif out and not l.startswith("|"):
            break
    return out[0], out[1:]


def title(x, y, letter, text):
    S.letter(fig, x, y, letter, W, H)
    S.note(fig, x + 4.0, y + 0.25, text, W, H, fontsize=6.6, fontweight="bold")


def lab_ev(v):
    if v == 0:
        return "0"
    if v >= 50:
        return "%.0f" % v
    if v >= 10:
        return "%.1f" % v
    return ("%.2f" % v) if v >= 0.01 else ("%.4f" % v).rstrip("0")


# ================================================================== a: E-values (broken y-axis with 0 strip)
title(1.0, 2.0, "a", "Observed / expected false positives across E-values")


def parse_md_section_table(path, heading_substr=None):
    lines = open(path).read().splitlines()
    start = 0
    if heading_substr:
        start = next(k for k, l in enumerate(lines) if heading_substr in l) + 1
    rows = []
    for l in lines[start:]:
        if rows and not l.startswith("|"):
            break
        if l.startswith("|") and not set(l) <= set("|-: "):
            rows.append([c.strip() for c in l.strip().strip("|").split("|")])
    return rows[0], rows[1:]


def parse_interval(s):
    a, b = s.split("-")
    return float(a), float(b)


def fmt_count(v):
    if v >= 10000:
        return "%.1fk" % (v / 1000.0)
    if v >= 1000:
        return "%.2fk" % (v / 1000.0)
    if v >= 100:
        return "%.0f" % round(v)
    if v >= 1:
        return "%.1f" % v
    return "%.2f" % v


ic, ic_cnt, other, other_ci = {}, {}, {}, {}
exp_fp = {}

for r in tsv(P_EV221):
    if r["panel"] != "a":
        continue
    e = r["level"].replace("E<=", "")
    if r["series"].startswith(("ICARUS2 --exhaustive", "ICARUS 2.21.0 --exhaustive")):
        ic[("AlphaFold 99k", e)] = (float(r["observed_over_expected"]), float(r["low"]), float(r["high"]),
                                    P_EV221, "panel=a series=%s level=%s" % (r["series"], r["level"]))
        ic_cnt[("AlphaFold 99k", e)] = (int(float(r["observed"])), float(r["expected"]))
        exp_fp[("AlphaFold 99k", e)] = float(r["expected"])
    elif r["series"].startswith("Foldseek"):
        other[("AlphaFold 99k", e, "Foldseek")] = (float(r["observed_over_expected"]), P_EV221,
                                                   "panel=a series=%s level=%s" % (r["series"], r["level"]))
    elif r["series"].startswith("Reseek"):
        other[("AlphaFold 99k", e, "Reseek")] = (float(r["observed_over_expected"]), P_EV221,
                                                 "panel=a series=%s level=%s" % (r["series"], r["level"]))

for r in tsv(P_PARTA):
    if r["version"] == "2.21.0":
        e = r["evalue_at_most"]
        exp_v = 1877.0 * float(r["announced_per_query"])
        ic[("PDB-2025", e)] = (
            float(r["found_per_announced"]), float(r["q_low"]), float(r["q_high"]), P_PARTA,
            "version=2.21.0 evalue_at_most=%s (found_per_announced, q_low, q_high)" % e)
        ic_cnt[("PDB-2025", e)] = (int(float(r["wrong_hits"])), exp_v)
        exp_fp[("PDB-2025", e)] = exp_v

for r in tsv(P_SCOP):
    if r["run"] == "2.21.0":
        e = r["evalue_at_most"]
        exp_v = float(r["queries"]) * float(r["announced_per_query"])
        ic[("SCOP40", e)] = (
            float(r["found_per_announced"]), float(r["low"]), float(r["high"]), P_SCOP,
            "run=2.21.0 evalue_at_most=%s" % e)
        ic_cnt[("SCOP40", e)] = (int(float(r["wrong_hits"])), exp_v)
        exp_fp[("SCOP40", e)] = exp_v

for r in tsv(P_RS_SCOP):
    if r["measure"] == "pvalue_x_11211" and r["evalue_at_most"] in ("1", "10"):
        e = r["evalue_at_most"]
        other[("SCOP40", e, "Reseek")] = (
            float(r["found_per_announced"]), P_RS_SCOP,
            "measure=pvalue_x_11211 evalue_at_most=%s (wrong_hits=%s, 95%% CI %s-%s)" %
            (e, r["wrong_hits"], r["ci2000_low"], r["ci2000_high"]))
        other_ci[("SCOP40", e, "Reseek")] = (float(r["ci2000_low"]), float(r["ci2000_high"]))

_, rows_a = parse_md_section_table(P_IND_A, "### False positive: another ECOD X-group")
for row in rows_a:
    prog, e_s, oe_s, ci_s = row[0], row[1], row[4], row[5]
    if prog in ("Foldseek", "Reseek") and e_s in ("1", "10"):
        other[("PDB-2025", e_s, prog)] = (float(oe_s), P_IND_A,
                                          "another ECOD X-group | program=%s E<=%s (95%% query CI %s)" % (prog, e_s, ci_s))
        other_ci[("PDB-2025", e_s, prog)] = parse_interval(ci_s)

_, rows_b = parse_md_section_table(P_IND_B, "| program | E <= |")
for row in rows_b:
    prog_raw, e_s, oe_s, ci_s = row[0], row[1], row[4], row[5]
    if prog_raw == "Foldseek, the models as they are" and e_s in ("0.01", "0.1", "1", "10"):
        other[("AlphaFold 99k", e_s, "Foldseek")] = (
            float(oe_s), P_IND_B, "Foldseek default | E<=%s (95%% query CI %s)" % (e_s, ci_s))
        other_ci[("AlphaFold 99k", e_s, "Foldseek")] = parse_interval(ci_s)
    elif prog_raw == "Reseek, the models as they are" and e_s == "10":
        other_ci[("AlphaFold 99k", "10", "Reseek")] = parse_interval(ci_s)

_, rows_s = parse_md_section_table(P_SCOP_REP, "## False positive: another fold, Rossmann-like folds")
for row in rows_s:
    if row[0] == "Foldseek" and row[1] in ("1", "10"):
        e_s = row[1]
        parts = row[4].split("(")
        oe_v = float(parts[0].strip())
        ci_s = parts[1].rstrip(")").strip()
        other[("SCOP40", e_s, "Foldseek")] = (
            oe_v, P_SCOP_REP, "another fold (Foldseek rule) | Foldseek E<=%s (95%% query CI %s)" % (e_s, ci_s))
        other_ci[("SCOP40", e_s, "Foldseek")] = parse_interval(ci_s)

for r in tsv(P_EV):
    st = {"new PDB proteins": "PDB-2025", "AlphaFold models search": "AlphaFold 99k"}.get(r["set"], r["set"])
    if r["program"] == "ICARUS":
        continue
    k = (st, r["evalue_at_most"], r["program"])
    if k not in other:
        other[k] = (float(r["found_per_announced"]), P_EV,
                    "set=%s evalue_at_most=%s program=%s" % (r["set"], r["evalue_at_most"], r["program"]))

for e_zero in ("0.01", "0.1"):
    if ("AlphaFold 99k", e_zero, "Reseek") not in other:
        assert other[("AlphaFold 99k", "1", "Reseek")][0] == 0.0
        other[("AlphaFold 99k", e_zero, "Reseek")] = (
            0.0, P_EV, "AlphaFold 99k Reseek E<=%s (0 hits; subset of E<=1=0)" % e_zero)

sets_a = [
    ("PDB-2025", "PDB-2025", "n = 1,877", ("1", "10")),
    ("AlphaFold 99k", "AlphaFold 99k", "n = 200", ("0.01", "0.1", "1", "10")),
    ("SCOP40", "SCOP40", "n = 1,000", ("1", "10")),
]

# Stacked broken-axis geometry: upper log axis (10^-3..600) + 1.5 mm gap + lower 0-baseline strip
AXA_X, AXA_W = 12.2, 78.5
AXA_TOP, AXA_H = 12.2, 35.8
BRK_GAP = 1.5
AXA0_TOP, AXA0_H = AXA_TOP + AXA_H + BRK_GAP, 5.0

axa = S.axes_mm(fig, AXA_X, AXA_TOP, AXA_W, AXA_H, W, H)
axa0 = S.axes_mm(fig, AXA_X, AXA0_TOP, AXA_W, AXA0_H, W, H)

axa.set_yscale("log")
YMIN_LOG, YMAX = 0.001, 560.0
axa.set_ylim(YMIN_LOG, YMAX)
axa.spines["bottom"].set_visible(False)
axa.tick_params(axis="x", bottom=False, labelbottom=False)

axa0.set_ylim(-0.55, 0.55)
axa0.axhline(0.0, color="#dcdad4", lw=0.55, zorder=0)

# Functional reference band (0.5-2.0) and ideal 1.0 line only (no chart gridlines)
axa.axhspan(0.5, 2.0, color="#edf4fc", alpha=0.75, zorder=0, lw=0)
axa.axhline(1.0, color=S.INK, lw=1.15, zorder=1)

TX, GG = 1.0, 0.78
OFF = {"ICARUS2": -0.22, "Foldseek": 0.0, "Reseek": 0.22}
MK = {"Foldseek": ("D", G_DARK, 2.75), "Reseek": ("s", G_MID, 2.7)}


def fmt_obs(v):
    if v >= 10000:
        return "%.1fk" % (v / 1000.0)
    if v >= 1000:
        return "%.2fk" % (v / 1000.0)
    return "%d" % v


xt, xl, xexp = [], [], []
xg = 0.0
for i, (st, stitle, nlab, ths) in enumerate(sets_a):
    xs = [xg + j * TX for j in range(len(ths))]
    if i % 2 == 1:
        axa.axvspan(xs[0] - 0.50, xs[-1] + 0.50, color="#f5f4f0", zorder=-1, lw=0)
        axa0.axvspan(xs[0] - 0.50, xs[-1] + 0.50, color="#f5f4f0", zorder=-1, lw=0)
    xm = (xs[0] + xs[-1]) / 2.0
    axa.text(xm, 355, stitle, ha="center", va="center", fontsize=5.4, fontweight="bold", color=S.INK)
    axa.text(xm, 175, nlab, ha="center", va="center", fontsize=5.0, color=S.MUTED)
    for x, e in zip(xs, ths):
        xt.append(x)
        xl.append(e)
        xexp.append(fmt_count(exp_fp[(st, e)]))
        m, lo, hi, src, key = ic[(st, e)]
        obs_n, exp_n = ic_cnt[(st, e)]
        xi = x + OFF["ICARUS2"]
        axa.plot([xi], [m], "o", ms=3.5, color=IC_MAIN, mec="white", mew=0.4, zorder=4)
        cnt_s = "%s/%s" % (fmt_obs(obs_n), fmt_count(exp_n))

        # Alternating above/below or staggered placement so 5.0 pt labels have zero collision
        if (st == "PDB-2025" and e == "10") or (st == "AlphaFold 99k" and e in ("0.1", "10")):
            axa.text(xi, m * 0.64, "%.2f" % m, fontsize=5.0, fontweight="bold",
                     color=S.INK, ha="center", va="top", zorder=5)
            axa.text(xi, m * 0.28, cnt_s, fontsize=5.0,
                     color=S.MUTED, ha="center", va="top", zorder=5)
        elif st == "SCOP40" and e == "1":
            # Stagger SCOP40 E<=1 higher with subtle leader line so E<=10 beside it has wide clearance
            axa.plot([xi, xi], [m * 1.18, 6.2], color=S.MUTED, lw=0.35, zorder=2)
            axa.text(xi, 6.6, cnt_s, fontsize=5.0,
                     color=S.MUTED, ha="center", va="bottom", zorder=5)
            axa.text(xi, 14.0, "%.2f" % m, fontsize=5.0, fontweight="bold",
                     color=S.INK, ha="center", va="bottom", zorder=5)
        else:
            y_cnt = max(m * 1.55, 1.45)
            axa.text(xi, y_cnt, cnt_s, fontsize=5.0,
                     color=S.MUTED, ha="center", va="bottom", zorder=5)
            axa.text(xi, y_cnt * 2.15, "%.2f" % m, fontsize=5.0, fontweight="bold",
                     color=S.INK, ha="center", va="bottom", zorder=5)
        ROWS.append(("a", "%s | E<=%s | ICARUS2" % (stitle, e), m, lo, hi, src, key))

        for prog in ("Foldseek", "Reseek"):
            if (st, e, prog) not in other:
                continue
            v, src, key = other[(st, e, prog)]
            mk, col, ms = MK[prog]
            xp = x + OFF[prog]
            ci_lo, ci_hi = other_ci.get((st, e, prog), ("", ""))
            ROWS.append(("a", "%s | E<=%s | %s" % (stitle, e, prog), v, ci_lo, ci_hi, src, key))
            if v == 0.0:
                axa0.plot([xp], [0.0], mk, ms=ms, color=col, mec="white", mew=0.35, zorder=4)
                axa0.text(xp + 0.12, 0.0, "0", fontsize=5.0, color=S.INK2, va="center", ha="left", zorder=5)
                continue
            axa.plot([xp], [v], mk, ms=ms, color=col, mec="white", mew=0.35, zorder=4)
            if prog == "Reseek":
                if st == "SCOP40":
                    axa.text(xp, v * 0.62, lab_ev(v), fontsize=5.0, color=S.INK2, va="top", ha="center")
                elif st == "AlphaFold 99k":
                    axa.text(xp - 0.12, v, lab_ev(v), fontsize=5.0, color=S.INK2, va="center", ha="right")
                elif st == "PDB-2025" and e == "10":
                    axa.text(xp + 0.12, v, lab_ev(v), fontsize=5.0, color=S.INK2, va="center", ha="left")
                else:
                    axa.text(xp - 0.12, v, lab_ev(v), fontsize=5.0, color=S.INK2, va="center", ha="right")
            else:
                axa.text(xp + 0.12, v, lab_ev(v), fontsize=5.0, color=S.INK2, va="center", ha="left")
    xg = xs[-1] + TX + GG

# Legend above Panel a
for k, (labl, mk, col, ms) in enumerate((("ICARUS2", "o", IC_MAIN, 3.45),
                                          ("Foldseek", "D", G_DARK, 2.75),
                                          ("Reseek", "s", G_MID, 2.7))):
    kx = 13.0 + k * 18.5
    S.f34_glyph(fig, kx, 8.2, W, H, marker=mk, color=col, ms=ms, mew=0.35)
    S.note(fig, kx + 2.0, 7.1, labl, W, H, fontsize=5.3, color=S.INK if k == 0 else S.INK2,
           fontweight="bold" if k == 0 else "normal")
fig.text(*S.f34_xy(AXA_X + AXA_W, 7.2, W, H), "counts: obs/exp FP", fontsize=5.0, color=S.MUTED,
         va="top", ha="right")

# Right-side callouts on upper log axis
xr = xt[-1] + 0.58
axa.text(xr, 1.25, "1 = ideal", fontsize=5.0, color=S.INK, va="bottom", ha="left", fontweight="bold")
axa.text(xr, 11.5, "↑ optimistic", fontsize=5.0, color=S.INK2, va="bottom", ha="left")
axa.text(xr, 0.08, "↓ conservative", fontsize=5.0, color=S.INK2, va="top", ha="left")

XLIM_A = (-0.98, xt[-1] + 2.48)
axa.set_xlim(*XLIM_A)
axa0.set_xlim(*XLIM_A)

axa.set_yticks([0.001, 0.01, 0.1, 1, 10, 100])
axa.set_yticklabels(["0.001", "0.01", "0.1", "1", "10", "100"], fontsize=5.1)
axa.minorticks_off()

axa0.set_yticks([0.0])
axa0.set_yticklabels(["0"], fontsize=5.1)
axa0.set_xticks(xt)
axa0.set_xticklabels(xl, fontsize=5.05)
axa0.tick_params(axis="x", length=0, pad=1.4)

for x, ex_s in zip(xt, xexp):
    axa0.text(x, -1.32, ex_s, fontsize=5.0, color=S.MUTED, ha="center", va="top", clip_on=False)
axa0.text(XLIM_A[0] - 0.08, -1.32, "exp. FP:", fontsize=5.0, color=S.MUTED, ha="right", va="top", clip_on=False)
axa0.set_xlabel("Nominal E-value threshold (E ≤)", labelpad=11.0)

for yb_mm in (AXA_TOP + AXA_H, AXA0_TOP):
    fx0, fy0 = S.f34_xy(AXA_X - 0.85, yb_mm + 0.55, W, H)
    fx1, fy1 = S.f34_xy(AXA_X + 0.85, yb_mm - 0.55, W, H)
    fig.add_artist(Line2D([fx0, fx1], [fy0, fy1], color=S.INK2, lw=0.65, transform=fig.transFigure, zorder=10))

mid_y_mm = AXA_TOP + (AXA_H + BRK_GAP + AXA0_H) / 2.0
fx_yl, fy_yl = S.f34_xy(2.2, mid_y_mm, W, H)
fig.text(fx_yl, fy_yl, "Observed / expected FP", rotation=90, ha="center", va="center", fontsize=6.0, color=S.INK)


# ================================================================== b: Pairwise speed — CPU only (1 core)
title(94.0, 2.0, "b", "Single-core CPU pairwise alignment runtime")

hdr, trs = md_table("Two structures (set J)")
NAMES_B = {
    "icarus2": "ICARUS2",
    "tmalign": "TM-align",
    "usalign": "US-align",
    "foldseek_lol": "LoL-align",
    "reseek": "Reseek",
    "kpax": "KPAX",
    "kpax_flex": "KPAX flexible",
    "foldseek_tm": "Foldseek (TM mode)",
    "fatcat_rigid": "FATCAT rigid",
    "fatcat_flex": "FATCAT flexible",
}
t_wall, t_cpu = {}, {}
for row in trs:
    st, prog = row[0].split("/")
    if prog not in NAMES_B:
        continue
    t_wall.setdefault(NAMES_B[prog], {})[st] = (float(row[2]) * 1000.0, row[0])
    t_cpu.setdefault(NAMES_B[prog], {})[st] = (None if row[3] == "n/a" else float(row[3]) * 1000.0)

order_b = sorted(t_wall, key=lambda p: max(v[0] for v in t_wall[p].values()))
axb = S.axes_mm(fig, 123.5, 13.0, 38.5, 42.0, W, H)
axb.set_xscale("log")
XBASE = 8.0

bh = 0.30
for i, p in enumerate(order_b):
    y = len(order_b) - 1 - i
    rp_ms, rp_key = t_wall[p]["ripc"]
    ss_ms, ss_key = t_wall[p]["sisy"]
    is_ic = p == "ICARUS2"
    c_ripc = IC_MAIN if is_ic else G_MID
    c_sisy = IC_LITE if is_ic else G_LITE
    axb.barh(y + bh / 2 + 0.02, rp_ms - XBASE, left=XBASE, height=bh, color=c_ripc, edgecolor="none", zorder=3)
    axb.barh(y - bh / 2 - 0.02, ss_ms - XBASE, left=XBASE, height=bh, color=c_sisy, edgecolor="none", zorder=3)
    fmt_p = ("%.1f / %.1f" % (rp_ms, ss_ms)) if rp_ms < 100 else ("%d / %d" % (int(rp_ms + 0.5), int(ss_ms + 0.5)))
    axb.annotate(fmt_p, xy=(1.42, y), xycoords=("axes fraction", "data"), fontsize=5.0,
                 va="center", ha="right", annotation_clip=False,
                 color=S.INK if is_ic else S.INK2,
                 fontweight="bold" if is_ic else "normal")
    for st, (ms_v, skey) in (("ripc", t_wall[p]["ripc"]), ("sisy", t_wall[p]["sisy"])):
        cpu_v = t_cpu[p][st]
        note_cpu = "" if cpu_v is None else ("; median CPU %.1f ms" % cpu_v)
        ROWS.append(("b", "%s | %s | CPU only (1 core) median wall ms per pair" %
                     ("RIPC (40 pairs)" if st == "ripc" else "SISY (68 pairs)", p),
                     round(ms_v, 2), "", "", P_TIME,
                     "set J table: %s, median wall s x 1000%s" % (skey, note_cpu)))

axb.set_yticks(range(len(order_b)))
axb.set_yticklabels(order_b[::-1], fontsize=5.3)
for tl in axb.get_yticklabels():
    if tl.get_text() == "ICARUS2":
        tl.set_fontweight("bold")
        tl.set_color(S.INK)
axb.tick_params(axis="y", length=0, pad=2.0)
axb.spines["left"].set_visible(False)
axb.set_xlim(XBASE, 250.0)
axb.set_xticks([10, 20, 50, 100, 200])
axb.set_xticklabels(["10", "20", "50", "100", "200"])
axb.minorticks_off()
axb.set_ylim(-0.65, len(order_b) - 0.35)
axb.set_xlabel("Median wall time, CPU only (ms/pair, 1 core, log)", labelpad=2.0)
axb.annotate("RIPC / SISY\n(ms, 1 core)", xy=(1.42, len(order_b) - 0.30), xycoords=("axes fraction", "data"),
             fontsize=5.0, color=S.MUTED, ha="right", va="bottom", annotation_clip=False, linespacing=0.98)

for col_ic, col_g, lbl, lx in ((IC_MAIN, G_MID, "RIPC (40 pairs)", 120.5),
                                (IC_LITE, G_LITE, "SISY (68 pairs)", 147.0)):
    ly = 8.4
    fx1, fy = S.f34_xy(lx, ly + 0.95, W, H)
    fig.add_artist(Rectangle((fx1, fy), 2.2 / W, 1.9 / H, facecolor=col_ic, edgecolor="none", transform=fig.transFigure))
    fx2, _ = S.f34_xy(lx + 2.5, ly + 0.95, W, H)
    fig.add_artist(Rectangle((fx2, fy), 2.2 / W, 1.9 / H, facecolor=col_g, edgecolor="none", transform=fig.transFigure))
    S.note(fig, lx + 5.3, ly - 1.0, lbl, W, H, fontsize=5.0, color=S.INK2)


# ================================================================== bottom row: c (GPU) & d (Multi-node)
ROW2 = 71.5
gpu_data = json.load(open(P_GPU_OPT))

# c: GPU acceleration (1 H100, 24 physical cores, up to 48 threads via 2x SMT)
title(1.0, ROW2, "c", "ICARUS2 GPU acceleration (1 H100, 24 physical cores)")
axc = S.axes_mm(fig, 12.5, ROW2 + 8.5, 73.0, 36.5, W, H)
STY = {
    "gpu": dict(ls="-", color=IC_DARK, mfc=IC_DARK, mec="white", mew=0.4),
    "cpu": dict(ls=(0, (2.8, 1.4)), color=IC_MAIN, mfc="white", mec=IC_MAIN, mew=0.8),
}
thr = {"gpu": [], "cpu": []}
ratios = []
for th_s in sorted(gpu_data["threads"]["CPU only"].keys(), key=int):
    n = int(th_s)
    c_pps = float(gpu_data["threads"]["CPU only"][th_s])
    g_pps = float(gpu_data["threads"]["CPU + GPU"][th_s])
    c_w = gpu_data["threads_detail"]["CPU only"][th_s]["wall_s"]
    g_w = gpu_data["threads_detail"]["CPU + GPU"][th_s]["wall_s"]
    thr["cpu"].append((n, c_pps))
    thr["gpu"].append((n, g_pps))
    ratios.append(g_pps / c_pps)
    ROWS.append(("c", "q5 x SCOPe40 | %d threads%s | CPU only (pairs/s)" % (n, " (2x SMT)" if n == 48 else ""),
                 round(c_pps, 1), "", "", P_GPU_OPT, "threads['CPU only']['%d'] (wall %.2f s)" % (n, c_w)))
    ROWS.append(("c", "q5 x SCOPe40 | %d threads%s | CPU + GPU (pairs/s)" % (n, " (2x SMT)" if n == 48 else ""),
                 round(g_pps, 1), "", "", P_GPU_OPT, "threads['CPU + GPU']['%d'] (wall %.2f s)" % (n, g_w)))

# Functional guide: 24 physical cores -> 48 threads (2x SMT) transition (no background gridlines)
axc.axvline(24, color="#dfddd8", lw=0.65, ls=":", zorder=1)
axc.text(22.8, 195, "24 phys. cores", fontsize=5.0, color=S.MUTED, ha="right", va="bottom")

for mode in ("gpu", "cpu"):
    pts = sorted(thr[mode])
    st = STY[mode]
    axc.plot([p[0] for p in pts], [p[1] for p in pts], ls=st["ls"], color=st["color"], lw=1.15,
             marker="o", ms=3.3, mfc=st["mfc"], mec=st["mec"], mew=st["mew"], zorder=3)

axc.set_xscale("log", base=2)
axc.set_yscale("log")
axc.set_xticks([1, 2, 4, 8, 16, 24, 48])
axc.set_xticklabels(["1", "2", "4", "8", "16", "24", "48\n(2× SMT)"], fontsize=5.15, linespacing=0.95)
axc.minorticks_off()
axc.set_yticks([300, 1000, 3000, 10000])
axc.set_yticklabels(["300", "1,000", "3,000", "10,000"])
axc.set_ylim(175, 16000)
axc.set_xlim(0.8, 78)
axc.set_xlabel("CPU threads (24 physical cores, 1 H100 GPU)", labelpad=1.5)
axc.set_ylabel("Throughput (pairs/s)")

# Coloured line+marker swatches next to dark-ink legend labels in upper-left of Panel c
tr_c = axc.transAxes
for k_l, (m_key, lbl_l, bld) in enumerate((("gpu", "CPU + GPU (1 H100)", True), ("cpu", "CPU only", False))):
    yy_l = 0.91 - k_l * 0.115
    st = STY[m_key]
    axc.plot([0.03, 0.125], [yy_l, yy_l], ls=st["ls"], color=st["color"], lw=1.15, transform=tr_c, zorder=6)
    axc.plot([0.0775], [yy_l], marker="o", ms=3.1, mfc=st["mfc"], mec=st["mec"], mew=st["mew"],
             ls="none", transform=tr_c, zorder=7)
    axc.text(0.148, yy_l, lbl_l, transform=tr_c, fontsize=5.1,
             fontweight="bold" if bld else "normal", color=S.INK if bld else S.INK2, va="center", ha="left")
axc.text(0.03, 0.67, "%.2f–%.2f× speedup" % (min(ratios), max(ratios)), transform=tr_c,
         fontsize=5.0, color=S.INK2, ha="left", va="center")

g48 = dict(thr["gpu"])[48]
c48 = dict(thr["cpu"])[48]
axc.text(48, g48 * 1.18, format(round(g48), ","), fontsize=5.0, fontweight="bold", color=S.INK, ha="center", va="bottom")
axc.text(48, c48 * 0.76, format(round(c48), ","), fontsize=5.0, color=S.INK2, ha="center", va="top")


# d: Multi-node scaling (1-4 HPC nodes, 4 H100 each)
title(94.0, ROW2, "d", "ICARUS2 multi-node scaling (4.48M pairs)")
axd = S.axes_mm(fig, 106.5, ROW2 + 8.5, 52.5, 36.5, W, H)
nodes = {"gpu": [], "cpu": []}
for n_s in sorted(gpu_data["nodes"]["CPU + GPU"].keys(), key=int):
    n = int(n_s)
    nodes["gpu"].append((n, float(gpu_data["nodes_detail"]["CPU + GPU"][n_s]["wall_s"]),
                         float(gpu_data["nodes"]["CPU + GPU"][n_s])))
    nodes["cpu"].append((n, float(gpu_data["nodes_detail"]["CPU only"][n_s]["wall_s"]),
                         float(gpu_data["nodes"]["CPU only"][n_s])))

for mode in ("gpu", "cpu"):
    pts = sorted(nodes[mode])
    x = np.array([p[0] for p in pts])
    rate = np.array([p[2] for p in pts]) / 1000.0
    st = STY[mode]
    axd.plot([1, 4], [rate[0], 4 * rate[0]], color="#cfcdc7", lw=0.75, ls=":", zorder=1)
    axd.plot(x, rate, ls=st["ls"], color=st["color"], lw=1.15, marker="o", ms=3.3,
             mfc=st["mfc"], mec=st["mec"], mew=st["mew"], zorder=3)
    for n, wall, pps in pts:
        eff = 100.0 * pts[0][1] / (n * wall)
        ROWS.append(("d", "q400 x SCOPe40 (4,484,400 pairs) | %d HPC nodes | %s (pairs/s)" %
                     (n, "CPU + GPU" if mode == "gpu" else "CPU only"), round(pps, 1), "", "", P_GPU_OPT,
                     "nodes['%s']['%d'] (wall %.2f s; %.1f%% of linear)" %
                     ("CPU + GPU" if mode == "gpu" else "CPU only", n, wall, eff)))
    eff = 100.0 * pts[0][1] / (pts[-1][0] * pts[-1][1])
    lbl_r = "%.1fk/s (%.0f%%)" % (rate[-1], eff)
    axd.text(4.15, rate[-1], lbl_r, fontsize=5.0, va="center", ha="left",
             color=S.INK if mode == "gpu" else S.INK2,
             fontweight="bold" if mode == "gpu" else "normal", clip_on=False)
    ROWS.append(("d", "4 HPC nodes | %s | %% of linear scaling" % ("CPU + GPU" if mode == "gpu" else "CPU only"),
                 round(eff, 1), "", "", P_GPU_OPT, "nodes_detail: 1-node wall / (4 x 4-node wall)"))

# Coloured line+marker swatches next to dark-ink legend labels in upper-left of Panel d
tr_d = axd.transAxes
for k_l, (m_key, lbl_l, bld) in enumerate((("gpu", "CPU + GPU", True), ("cpu", "CPU only", False))):
    yy_l = 0.91 - k_l * 0.115
    st = STY[m_key]
    axd.plot([0.03, 0.155], [yy_l, yy_l], ls=st["ls"], color=st["color"], lw=1.15, transform=tr_d, zorder=6)
    axd.plot([0.0925], [yy_l], marker="o", ms=3.1, mfc=st["mfc"], mec=st["mec"], mew=st["mew"],
             ls="none", transform=tr_d, zorder=7)
    axd.text(0.185, yy_l, lbl_l, transform=tr_d, fontsize=5.1,
             fontweight="bold" if bld else "normal", color=S.INK if bld else S.INK2, va="center", ha="left")

axd.text(3.38, 100.0, "linear scaling", fontsize=5.0, color=S.MUTED, ha="right", va="bottom")
axd.set_xticks([1, 2, 4])
axd.set_xlim(0.75, 4.25)
axd.set_ylim(0, 114)
axd.set_yticks([0, 20, 40, 60, 80, 100])
axd.spines["left"].set_bounds(0, 100)
axd.set_xlabel("HPC nodes (4 H100 GPUs each)", labelpad=2.0)
axd.set_ylabel("Throughput (thousand pairs/s)")

S.save(fig, "fig4")
C.write_values("fig4", ROWS)
print("Saved Wave 5 fig4.{pdf,png} successfully.")
