#!/usr/bin/env python3
"""Extended Data Fig. 8 (formerly ED Fig. 9 / ed10_prefilter_cost) for ICARUS2:
Constellation index homolog retention & prefiltering resources on all 546,223 Swiss-Prot models
(99 benchmark queries, 32 threads, 16-core Intel Xeon w5-3435X).

Sources (100% v2.21.0 + Batch 5 primary files):
  a  Candidate homolog retention: data/evalue/next/partB/labels.npz +
     data/v221_bench/icarus/swissprot/{default,fast}.tsv +
     data/v221_bench/comp/swissprot/{lolalign.tsv.gz,foldseek.m8.gz}
  b  Prefiltering runtime, memory, and disk cost:
     data/v221_timing/TIMINGS_V221.md (set C) & data/v221_timing/C/index_files.txt
Writes figures_v221/ed10_prefilter_cost.{pdf,png,_preview.png,_values.tsv}.
"""
import gzip
import os

import numpy as np

import nmstyle as S
import v221common as C

R = S.ROOT
P_TIME = os.path.join(R, "data", "v221_timing", "TIMINGS_V221.md")
P_IDX = os.path.join(R, "data", "v221_timing", "C", "index_files.txt")
P_LAB = os.path.join(R, "data", "evalue", "next", "partB", "labels.npz")
P_SP_DEF = os.path.join(R, "data", "v221_bench", "icarus", "swissprot", "default.tsv")
P_SP_FAST = os.path.join(R, "data", "v221_bench", "icarus", "swissprot", "fast.tsv")
P_SP_LOL = os.path.join(R, "data", "v221_bench", "comp", "swissprot", "lolalign.tsv.gz")
P_SP_FS = os.path.join(R, "data", "v221_bench", "comp", "swissprot", "foldseek.m8.gz")

IC_MAIN = S.ICARUS
IC_FAST = "#7ab2ef"
G_DARK = "#66645e"
G_LITE = "#bfbdb6"

ROWS = []

# ------------------------------------------------------------------ Panel a data: exact Swiss-Prot 99q retention
lab_npz = np.load(P_LAB, allow_pickle=True)
qnames = list(lab_npz["queries"])
tnames = list(lab_npz["targets"])
q2i = {q: i for i, q in enumerate(qnames)}
t2i = {t: i for i, t in enumerate(tnames)}
TA = lab_npz["TA"]


def read_pairs(path, is_gz=False, has_hdr=True):
    op = gzip.open if is_gz else open
    hits = {}
    tot_q = {}
    with op(path, "rt") as f:
        if has_hdr:
            next(f)
        for line in f:
            p = line.split("\t", 2)
            q, t = p[0], p[1]
            if q.endswith(".pdb") or q.endswith(".cif"):
                q = q[:-4]
            if t.endswith(".pdb") or t.endswith(".cif"):
                t = t[:-4]
            if q == t:
                continue
            tot_q[q] = tot_q.get(q, 0) + 1
            qi = q2i.get(q)
            ti = t2i.get(t)
            if qi is not None and ti is not None:
                hits.setdefault(qi, set()).add(ti)
    return hits, tot_q


def_hits, def_tot = read_pairs(P_SP_DEF, False, True)
q99 = sorted(q2i[q] for q in def_tot if q in q2i)
assert len(q99) == 99

rng = np.random.default_rng(20261023)
idx_boot = rng.integers(0, len(q99), size=(2000, len(q99)))

ret_specs = [
    ("ICARUS2\n(default)", "ICARUS2 (default)", P_SP_DEF, False, True, IC_MAIN, True, "3,309", True),
    ("ICARUS2\n--fast", "ICARUS2 --fast", P_SP_FAST, False, True, IC_FAST, True, "1,221", False),
    ("Foldseek\n(-e inf)", "Foldseek (-e inf)", P_SP_LOL, True, True, G_DARK, False, "4,000", True),
    ("Foldseek\n(default)", "Foldseek (default, -e 10)", P_SP_FS, True, False, G_LITE, False, "1,135", False),
]
ret_data = []
for short_lbl, full_lbl, path, is_gz, has_hdr, col, bold, med_lbl, dark_fill in ret_specs:
    hits, tot_q = (def_hits, def_tot) if path == P_SP_DEF else read_pairs(path, is_gz, has_hdr)
    rets = []
    for qi in q99:
        rel = set(np.flatnonzero(TA[qi]))
        if not rel:
            continue
        rets.append(100.0 * len(hits.get(qi, set()) & rel) / len(rel))
    arr = np.array(rets)
    bm = arr[idx_boot].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    med_c = float(np.median([tot_q.get(qnames[qi], 0) for qi in q99]))
    ret_data.append((short_lbl, full_lbl, float(arr.mean()), float(lo), float(hi), col, bold, med_lbl, med_c, dark_fill))
    ROWS.append(("a", "%s | mean per-query homolog retention (%%)" % full_lbl, round(float(arr.mean()), 2),
                 round(float(lo), 2), round(float(hi), 2), path,
                 "99 queries x 71,091 TA pairs in labels.npz; median non-self cands=%.0f" % med_c))

# ------------------------------------------------------------------ Panel b data: prefilter timing & disk size
t = {}
for l in open(P_TIME):
    if l.startswith("| ") and "(whole step)" in l and ("prefilter_q99" in l or "index_sp" in l):
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        t[c[0].replace(" (whole step)", "")] = (
            float(c[1].replace("CPU", "").replace(",", "")),
            float(c[2]),
            float(c[3]),
            c[0],
        )

size = {}
for l in open(P_IDX):
    f = l.split()
    if len(f) >= 9 and f[-1] in ("sp.icx", "sp.icdb"):
        size[f[-1]] = int(f[4]) / 1e9

# ------------------------------------------------------------------ Draw figure (180.0 x 70.0 mm)
W, H = 180.0, 70.0
fig = S.figure(W, H)

# Panel a
S.letter(fig, 1.0, 2.0, "a", W, H)
S.note(fig, 5.0, 2.2, "Candidate homolog retention (99 queries × 546,223 models)", W, H, fontsize=6.3, fontweight="bold")
axa = S.axes_mm(fig, 11.5, 12.0, 56.5, 38.5, W, H)

xs = np.arange(len(ret_data))
for i, (short_lbl, full_lbl, mean_v, lo, hi, col, bold, med_lbl, _, dark_fill) in enumerate(ret_data):
    axa.bar(i, mean_v, width=0.58, color=col, edgecolor="white", linewidth=0.3, zorder=3)
    axa.plot([i, i], [lo, hi], color=S.INK if bold else S.INK2, lw=0.75, zorder=4, solid_capstyle="butt")
    axa.text(i, hi + 1.8, "%.1f%%" % mean_v, ha="center", va="bottom", fontsize=5.2,
             fontweight="bold" if bold else "normal", color=S.INK if bold else S.INK2)
    axa.text(i, 3.4, "%s\ncands" % med_lbl, ha="center", va="bottom", fontsize=5.0,
             color="white" if dark_fill else S.INK, fontweight="bold" if bold else "normal",
             linespacing=0.95, zorder=5)

axa.set_xticks(xs)
axa.set_xticklabels(["" for _ in ret_data])
axa.tick_params(axis="x", length=0, pad=2.5)
for i, (short_lbl, full_lbl, mean_v, lo, hi, col, bold, med_lbl, _, _) in enumerate(ret_data):
    line1, line2 = short_lbl.split("\n")
    axa.text(i, -3.6, line1, ha="center", va="top", fontsize=5.1,
             fontweight="bold" if bold else "normal",
             color=S.INK if bold else S.INK2, clip_on=False)
    axa.text(i, -10.8, line2, ha="center", va="top",
             fontsize=5.0,
             fontfamily="Arial",
             fontweight="bold" if bold else "normal",
             color=S.INK if bold else S.INK2, clip_on=False)
axa.set_ylim(0, 95)
axa.set_yticks([0, 20, 40, 60, 80])
axa.tick_params(axis="y", labelsize=5.2)
axa.spines["left"].set_bounds(0, 80)
axa.set_ylabel("Mean homolog retention (%)", fontsize=5.8)
S.note(fig, 11.5, 61.8,
       "Mean per-query retention over 71,091 true homologs (95% CI);\n"
       "numbers inside bars show median candidates per query.",
       W, H, fontsize=5.0, color=S.INK2, linespacing=1.18)

# Panel b
S.letter(fig, 73.5, 2.0, "b", W, H)
S.note(fig, 77.5, 2.2, "Prefilter runtime & memory (546,223 models, 99 queries)", W, H, fontsize=6.3, fontweight="bold")

items = [
    ("Wall time\nwarm (s)", "icarus_prefilter_q99_warm", "fs_prefilter_q99_warm", 1, [0, 3, 6], 6.45, 80.0),
    ("Wall time\ncold (s)", "icarus_prefilter_q99_cold", "fs_prefilter_q99_cold", 1, [0, 5, 10], 11.8, 105.0),
    ("CPU time\nwarm (s)",  "icarus_prefilter_q99_warm", "fs_prefilter_q99_warm", 0, [0, 60, 120], 144.0, 132.0),
    ("Peak memory\n(GB)",   "icarus_prefilter_q99_warm", "fs_prefilter_q99_warm", 2, [0, 1, 2, 3], 3.65, 158.0),
]
pw = 18.0
for k, (lab, ki, kf, col_i, yticks, ymax, x_pos) in enumerate(items):
    ic_v, fs_v = t[ki][col_i], t[kf][col_i]
    ab = S.axes_mm(fig, x_pos, 15.5, pw, 35.0, W, H)
    ab.bar([0, 1], [ic_v, fs_v], color=[IC_MAIN, G_DARK], width=0.60, edgecolor="white", linewidth=0.3)
    for xx, vv, is_ic in ((0, ic_v, True), (1, fs_v, False)):
        ab.text(xx, vv + ymax * 0.025, ("%.2f" % vv) if vv < 10 else ("%.1f" % vv), ha="center", va="bottom",
                fontsize=5.0, fontweight="bold" if is_ic else "normal", color=S.INK if is_ic else S.INK2)
    ab.set_xlim(-0.58, 1.58)
    ab.set_xticks([0, 1])
    ab.set_xticklabels(["ICARUS2", "Foldseek"], fontsize=5.0)
    for tl in ab.get_xticklabels():
        if tl.get_text() == "ICARUS2":
            tl.set_fontweight("bold")
            tl.set_color(S.INK)
        else:
            tl.set_color(S.INK2)
    ab.set_ylim(0, ymax)
    ab.set_yticks(yticks)
    ab.tick_params(axis="y", labelsize=5.0, length=2.0, pad=1.5)
    ab.spines["left"].set_visible(True)
    ab.spines["left"].set_bounds(yticks[0], yticks[-1])
    ab.set_title(lab, fontsize=5.2, pad=3.5, linespacing=1.05, color=S.INK)
    for prog, key, v in (("ICARUS2", ki, ic_v), ("Foldseek", kf, fs_v)):
        ROWS.append(("b", "%s | %s" % (lab.replace("\n", " "), prog), v, "", "", P_TIME,
                     "set C headline row '%s', column %s" % (t[key][3], ["CPU s", "wall s", "peak GB"][col_i])))

S.note(fig, 77.5, 61.8,
       "Disk: %.2f GB index (.icx) + %.2f GB database (.icdb), built in %.0f s wall (%s CPU s, 32 threads)\n"
       "on a 16-core Intel Xeon w5-3435X (Foldseek database size not recorded in this run)." %
       (size["sp.icx"], size["sp.icdb"], t["index_sp"][1], format(round(t["index_sp"][0]), ",")),
       W, H, fontsize=5.0, color=S.INK2, linespacing=1.18)

ROWS.append(("b", "disk | ICARUS2 index sp.icx (GB)", round(size["sp.icx"], 3), "", "", P_IDX, "sp.icx bytes / 1e9"))
ROWS.append(("b", "disk | ICARUS2 structures sp.icdb (GB)", round(size["sp.icdb"], 3), "", "", P_IDX, "sp.icdb bytes / 1e9"))
ROWS.append(("b", "index build | wall s", t["index_sp"][1], "", "", P_TIME, "set C headline row 'index_sp (whole step)'"))
ROWS.append(("b", "index build | CPU s", t["index_sp"][0], "", "", P_TIME, "set C headline row 'index_sp (whole step)'"))

S.save(fig, "ed10_prefilter_cost")
C.write_values("ed10_prefilter_cost", ROWS)
print("Saved ed10_prefilter_cost.{pdf,png} successfully.")
