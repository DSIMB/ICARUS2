"""Panels f and g of Main Figure 5: two examples of `icarus msa` (v2.21.0).

f  Protein kinases (HOMSTRAD test family `kinase`, 15 structures, default method): where each program
   recovers the reference residue pairs, drawn on cAMP-dependent protein kinase (PDB 1CDK chain A) and
   along its chain.
g  Glutathione synthetases (BAliBASE reference 8 family `gsh`, 18 AlphaFold DB v6 models, `--method star`):
   the bacterial enzymes carry the two segments of the fold in the other order.

Inputs (written by fig5_examples_data.py and fig5_render_examples.py): fig5_build/*.tsv, *.png.
Called by fig5_msa.py: draw(fig, W, H, Y0, ROWS, colours).
"""
import csv
import os

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path
from PIL import Image

import nmstyle as S
import v221common as C


def bf(name):
    return C.asset_file("fig5_build", name)
CARD_BG, CARD_EDGE = "#F6F7F9", "#DFE3EA"
SEG_A, SEG_B, SEG_MISS, REF_GREY = "#E3A008", "#7E6FA8", "#DF7070", "#C2C4C9"
KEPT, MID, LOST, NOREF = "#148A58", "#F4E8C1", "#CF2D27", "#ECECEA"
CW, CH = 87.6, 67.8


def tsv(name):
    return list(csv.DictReader(open(bf(name)), delimiter="\t"))


def draw(fig, W, H, Y0, ROWS, col):
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    ax.set_zorder(-1)

    def text(x, y, s, size=5.2, color=S.INK, weight="normal", ha="left", va="baseline", **kw):
        return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, **kw)

    def rbox(x, y, w, h, fc="white", ec=S.HAIR, lw=0.5, r=1.5, z=1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=%g" % r,
                                    fc=fc, ec=ec, lw=lw, zorder=z))

    def crop_of(path, pad=8):
        im = Image.open(path).convert("RGBA")
        a = np.asarray(im)
        ys, xs = np.nonzero(a[:, :, 3] > 8)
        return im, (max(int(xs.min()) - pad, 0), max(int(ys.min()) - pad, 0),
                    min(int(xs.max()) + pad, a.shape[1]), min(int(ys.max()) + pad, a.shape[0]))

    def place(im, bb, x, y, w, h, scale):
        """Draw the crop bb of im centred in the box; returns the pixel -> mm mapping of the whole image."""
        nw, nh = (bb[2] - bb[0]) * scale, (bb[3] - bb[1]) * scale
        x0, y0 = x + (w - nw) / 2, y + (h - nh) / 2
        ax.imshow(np.asarray(im.crop(bb)), extent=(x0, x0 + nw, y0 + nh, y0), zorder=3, interpolation="lanczos")
        return lambda px, py: (x0 + (px - bb[0]) * scale, y0 + (py - bb[1]) * scale)

    def card(x, y, letter, title, sub):
        rbox(x, y, CW, CH, fc=CARD_BG, ec=CARD_EDGE, lw=0.55, r=1.8, z=0)
        text(x + 2.2, y + 2.0, letter, size=8.0, weight="bold", color=S.INK, va="top")
        text(x + 6.0, y + 2.3, title, size=6.5, weight="bold", color=S.INK, va="top")
        text(x + 6.0, y + 6.0, sub, size=5.0, color=S.INK2, va="top")

    BW, BH, BG = 26.6, 29.4, 1.9

    # ================================================================== f: protein kinases
    x0, y0 = 1.5, Y0
    card(x0, y0, "f", "Multiple alignment of 15 protein kinases",
         "HOMSTRAD, 15 structures · default method · drawn on cAMP-dependent protein kinase (1CDK)")
    sp = {r["program"]: r for r in tsv("kinase_sp.tsv")}
    for r in sp.values():
        ROWS.append(("f", "kinase (15 structures) | %s | SP (%%)" % r["program"], float(r["sp_pct"]), "", "",
                     os.path.join(S.ROOT, r["benchmark_file"]),
                     "column sp; %s of %s reference pairs (fig5_build/kinase_sp.tsv)" % (r["pairs_found"], r["pairs"])))
    shown = [("ICARUS", "ICARUS2", "icarus", col["ICARUS"]), ("FoldMason", "FoldMason", "foldmason", col["FoldMason plain"]),
             ("US-align -mm 4", "US-align -mm 4", "usalign", col["US-align"])]
    crops = [crop_of(bf("kinase_%s.png" % t)) for _, _, t, _ in shown]
    scale = min(min((BW - 3.0) / (bb[2] - bb[0]), (BH - 9.4) / (bb[3] - bb[1])) for _, bb in crops)
    for i, ((prog, lab, tag, c), (im, bb)) in enumerate(zip(shown, crops)):
        bx, by = x0 + 2.0 + i * (BW + BG), y0 + 10.0
        ic = prog == "ICARUS"
        rbox(bx, by, BW, BH, fc="white", ec=c if ic else S.HAIR, lw=0.95 if ic else 0.5, r=1.2)
        text(bx + BW / 2, by + 3.3, lab, size=5.5, weight="bold", color=S.INK, ha="center")
        place(im, bb, bx, by + 4.6, BW, BH - 9.4, scale)
        text(bx + BW / 2, by + BH - 1.6, "%.1f%% of reference pairs" % float(sp[prog]["sp_pct"]), size=5.1,
             weight="bold" if ic else "normal", color=S.INK if ic else S.INK2, ha="center")
        if i == 0:
            text(bx + 1.2, by + 7.4, "N-lobe", size=5.0, color=S.MUTED)
            text(bx + 1.2, by + BH - 5.0, "C-lobe", size=5.0, color=S.MUTED)

    # colour key of the renders (red <=70% -> cream 85% -> emerald green 100%)
    ky = y0 + 41.0
    cmap = LinearSegmentedColormap.from_list("kl", [LOST, MID, KEPT])
    text(x0 + 2.0, ky + 1.45, "≤70%", size=5.0, color=S.INK2)
    ax.imshow(np.linspace(0, 1, 128)[None, :], extent=(x0 + 6.3, x0 + 15.7, ky + 1.55, ky), cmap=cmap, aspect="auto",
              zorder=3)
    text(x0 + 16.4, ky + 1.45, "100% of residue ref. pairs recovered", size=5.0, color=S.INK2)
    ax.add_patch(Rectangle((x0 + 54.8, ky), 2.5, 1.55, fc=NOREF, ec=S.HAIR, lw=0.35, zorder=3))
    text(x0 + 57.9, ky + 1.45, "in fewer than 8 of 15 structures", size=5.0, color=S.INK2)

    # profile along the chain (zero background gridlines; coloured line swatches next to dark-ink labels)
    prof = [r for r in tsv("kinase_pka_residue.tsv") if int(r["pairs"]) >= 7]
    res = np.array([int(r["pka_residue"]) for r in prof])
    n = np.array([float(r["pairs"]) for r in prof])
    pa = S.axes_mm(fig, x0 + 9.5, y0 + 52.0, 75.5, 9.8, W, H)
    HALF = 4
    for prog, lab, tag, c in shown[::-1]:
        f = np.array([float(r[prog + "|found"]) for r in prof])
        sm = np.array([100 * f[(res >= r - HALF) & (res <= r + HALF)].sum() / n[(res >= r - HALF) & (res <= r + HALF)].sum()
                       for r in res])
        brk = np.where(np.diff(res) > 1)[0] + 1
        for seg_r, seg_v in zip(np.split(res, brk), np.split(sm, brk)):
            pa.plot(seg_r, seg_v, color=c, lw=1.15 if prog == "ICARUS" else 0.85, zorder=4 if prog == "ICARUS" else 3,
                    solid_capstyle="round")
        for lo, hi, name in ((44, 61, "β1–β2"), (84, 97, "αC"), (128, 136, "αD"), (184, 208, "activation segment"),
                             (241, 252, "αG")):
            m = (res >= lo) & (res <= hi)
            ROWS.append(("f", "kinase | %s | pairs recovered in %s, residues %d-%d (%%)" % (prog, name, lo, hi),
                         round(100 * f[m].sum() / n[m].sum(), 1), "", "", bf("kinase_pka_residue.tsv"),
                         "sum of found / sum of pairs over the residues of the range (pairs of the residue with the other structures)"))
    pa.set_xlim(30, 335)
    for yy_, (prog, lab, tag, c) in zip((73, 45, 17), shown):
        pa.plot([134, 142], [yy_, yy_], color=c, lw=1.25 if prog == "ICARUS" else 0.95,
                solid_capstyle="butt", zorder=6)
        pa.text(144.2, yy_, lab, fontsize=5.0, color=S.INK if prog == "ICARUS" else S.INK2,
                fontweight="bold" if prog == "ICARUS" else "normal", va="center", zorder=6)
    pa.set_ylim(0, 105)
    pa.set_yticks([0, 50, 100])
    pa.set_xticks([50, 100, 150, 200, 250, 300])
    pa.spines["left"].set_bounds(0, 100)
    pa.set_ylabel("Pairs recovered (%)", fontsize=5.1)
    pa.set_xlabel("Residue of cAMP-dependent protein kinase (9-residue running mean)", fontsize=5.1, labelpad=1.2)
    pa.tick_params(labelsize=5.0)
    pa.patch.set_alpha(0)
    tr = pa.get_xaxis_transform()
    for lo, hi, name in ((44, 61, "β1–β2"), (84, 97, "αC"), (128, 136, "αD"), (184, 208, "activation segment"),
                         (241, 252, "αG")):
        pa.plot([lo, hi], [1.08, 1.08], color=S.INK2, lw=0.9, transform=tr, clip_on=False, solid_capstyle="butt")
        pa.text((lo + hi) / 2, 1.14, name, transform=tr, ha="center", va="bottom", fontsize=5.0, color=S.INK2,
                linespacing=0.9)
    for lo, hi, name in ((40, 120, "N-lobe"), (128, 300, "C-lobe")):
        pa.plot([lo, hi], [1.46, 1.46], color=S.HAIR, lw=1.6, transform=tr, clip_on=False, solid_capstyle="butt")
        pa.text(hi if name == "C-lobe" else lo, 1.52, name, transform=tr, ha="right" if name == "C-lobe" else "left",
                va="bottom", fontsize=5.0, color=S.MUTED)

    # ================================================================== g: glutathione synthetases
    x0 = 1.5 + CW + 1.8
    card(x0, y0, "g", "Circularly permuted glutathione synthetases",
         "BAliBASE 8 (18 AlphaFold models) · same 3D fold, reversed segment order in bacteria")
    cut = {r["protein"]: int(r["last_resid_of_first_segment"]) for r in tsv("gsh_cuts.tsv")}
    lim = {r["protein"]: (int(r["first_resid"]), int(r["last_resid"])) for r in tsv("gsh_colour.tsv")}
    hN, hC = lim["GSHB_HUMAN"]
    eN, eC = lim["GSHB_ECOLI"]
    hA, hB = cut["GSHB_HUMAN"] - hN + 1, hC - cut["GSHB_HUMAN"]
    eB, eA = cut["GSHB_ECOLI"] - eN + 1, eC - cut["GSHB_ECOLI"]
    for r_, v in (("human A", hA), ("human B", hB), ("E. coli B", eB), ("E. coli A", eA)):
        ROWS.append(("g", "gsh | %s | residues of the segment in the model" % r_, v, "", "",
                     bf("gsh_cuts.tsv"), "segment limits: midpoint between the reference blocks of A and B"))

    # 1) Top 1D circular-permutation schematic + 3D colour key (y0 + 9.4 .. y0 + 21.0)
    sx, sy, sw, sh = x0 + 2.0, y0 + 9.4, CW - 4.0, 11.4
    rbox(sx, sy, sw, sh, fc="white", ec=S.HAIR, lw=0.5, r=1.1, z=1)
    # Left side of box: to-scale domain-order swap diagram
    dl, dwidth = sx + 12.6, 39.5
    u = dwidth / (hA + hB)
    yh, ye, bh_ = sy + 1.6, sy + 7.4, 2.3
    xe = dl + (hA + hB - eA - eB) * u / 2.0
    segs = {"hA": (dl, dl + hA * u), "hB": (dl + hA * u, dl + (hA + hB) * u),
            "eB": (xe, xe + eB * u), "eA": (xe + eB * u, xe + (eB + eA) * u)}
    text(dl - 3.6, yh + bh_ / 2 + 0.05, "Human", size=5.0, weight="bold", color=S.INK2, ha="right", va="center", zorder=5)
    text(dl - 3.6, ye + bh_ / 2 + 0.05, "$\\mathit{E.}\\,\\mathit{coli}$", size=5.0, weight="bold", color=S.INK2, ha="right", va="center", zorder=5)
    text(dl - 1.3, yh + bh_ / 2 + 0.05, "N", size=5.0, color=S.MUTED, ha="center", va="center", zorder=5)
    text(dl + dwidth + 1.3, yh + bh_ / 2 + 0.05, "C", size=5.0, color=S.MUTED, ha="center", va="center", zorder=5)
    text(xe - 1.3, ye + bh_ / 2 + 0.05, "N", size=5.0, color=S.MUTED, ha="center", va="center", zorder=5)
    text(xe + (eA + eB) * u + 1.3, ye + bh_ / 2 + 0.05, "C", size=5.0, color=S.MUTED, ha="center", va="center", zorder=5)
    for key, yy in (("hA", yh), ("hB", yh), ("eB", ye), ("eA", ye)):
        a, b = segs[key]
        c = SEG_A if key[1] == "A" else SEG_B
        ax.add_patch(Rectangle((a, yy), b - a, bh_, fc=c, ec="white", lw=0.4, zorder=4))
        text((a + b) / 2, yy + bh_ / 2 + 0.05, key[1] if key == "eA" else "Seg. " + key[1], size=5.0, weight="bold", color="white",
             ha="center", va="center", zorder=5)
    for ka, kb, c in (("hA", "eA", SEG_A), ("hB", "eB", SEG_B)):
        (a0, a1), (b0, b1) = segs[ka], segs[kb]
        y1, y2 = yh + bh_, ye
        ym = (y1 + y2) / 2.0
        verts = [(a0, y1), (a0, ym), (b0, ym), (b0, y2), (b1, y2), (b1, ym), (a1, ym), (a1, y1), (a0, y1)]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4,
                 Path.CURVE4, Path.CLOSEPOLY]
        ax.add_patch(PathPatch(Path(verts, codes), fc=c, ec="none", alpha=0.30, zorder=3))
    # Right side of box: explicit 3D colour key (decoupled from table headers below)
    kx = sx + 55.6
    ax.plot([kx - 1.8, kx - 1.8], [sy + 1.2, sy + sh - 1.2], color=S.HAIR, lw=0.4, zorder=2)
    key_items = [
        (REF_GREY, "Human (fixed ref.)"),
        (SEG_B,    "$\\mathit{E.}\\,\\mathit{coli}$ Seg. B (aligned)"),
        (SEG_A,    "$\\mathit{E.}\\,\\mathit{coli}$ Seg. A (aligned)"),
        (SEG_MISS, "$\\mathit{E.}\\,\\mathit{coli}$ Seg. A (unaligned)"),
    ]
    for ki, (kc, kl) in enumerate(key_items):
        ky_ = sy + 2.15 + ki * 2.45
        ax.add_patch(Rectangle((kx, ky_ - 1.05), 2.1, 1.4, fc=kc, ec="none", zorder=4))
        text(kx + 2.8, ky_, kl, size=5.0, color=S.INK2, va="center")

    # 2) Middle side-by-side 3D structural superpositions onto fixed Human GSHB (y0 + 21.7 .. y0 + 44.3)
    gcrops = [crop_of(bf("gsh_sup_%s.png" % t), pad=2) for t in ("collinear", "star")]
    SW3, SH3, SG3 = 41.0, 22.6, 1.6
    gscale = min(min((SW3 - 1.6) / (bb[2] - bb[0]), (SH3 - 6.6) / (bb[3] - bb[1])) for _, bb in gcrops)
    sup_specs = [
        ("Collinear MSA (FoldMason)", "Seg. B aligned (66%) · Seg. A missed (0%)", False),
        ("ICARUS2 --method star", "Both segments aligned (96% of A, 74% of B)", True),
    ]
    for i, ((head, sub3, is_ic), (im, bb)) in enumerate(zip(sup_specs, gcrops)):
        bx, by = x0 + 2.0 + i * (SW3 + SG3), y0 + 21.7
        rbox(bx, by, SW3, SH3, fc="white", ec=col["ICARUS (star)"] if is_ic else S.HAIR,
             lw=0.95 if is_ic else 0.5, r=1.2, z=1)
        text(bx + SW3 / 2, by + 2.9, head, size=5.3, weight="bold", color=S.INK, ha="center")
        place(im, bb, bx, by + 3.4, SW3, SH3 - 6.4, gscale)
        text(bx + SW3 / 2, by + SH3 - 1.2, sub3, size=5.0,
             weight="bold" if is_ic else "normal", color=S.INK if is_ic else S.INK2, ha="center")

    # 3) Bottom summary table with unmistakable column titles + header rule (y0 + 45.4 .. y0 + 66.8)
    seg = {(r["program"], r["segment"]): r for r in tsv("gsh_segments.tsv")}
    gsp = {r["program"]: r for r in tsv("gsh_sp.tsv")}
    progs = [("ICARUS (star)", "ICARUS2 --method star", col["ICARUS (star)"], True),
             ("ICARUS", "ICARUS2", col["ICARUS"], True),
             ("mTM-align", "mTM-align", col["mTM-align"], False),
             ("FoldMason refined", "FoldMason refined", col["FoldMason"], False),
             ("FoldMason", "FoldMason", col["FoldMason plain"], False),
             ("US-align -mm 4", "US-align -mm 4", col["US-align"], False)]
    ty = y0 + 47.4
    lab_r = x0 + 25.0
    charts = [("A", x0 + 26.8, "Segment A (%)"), ("B", x0 + 49.4, "Segment B (%)")]
    BWID = 16.0
    text(lab_r, ty, "Method", size=5.1, weight="bold", color=S.INK, ha="right")
    for s_, cx, head in charts:
        text(cx + (BWID + 4.0) / 2.0, ty, head, size=5.1, weight="bold", color=S.INK, ha="center")
    text(x0 + CW - 2.2, ty, "All pairs (%)", size=5.1, weight="bold", color=S.INK, ha="right")
    ax.plot([x0 + 2.0, x0 + CW - 2.0], [ty + 1.15, ty + 1.15], color=S.INK2, lw=0.5, zorder=3)
    for k, (prog, lab, c, ic) in enumerate(progs):
        yy = ty + 2.15 + k * 2.95
        if k == 0:
            rbox(x0 + 1.6, yy - 0.35, CW - 3.2, 2.85, fc="white", ec=col["ICARUS (star)"], lw=0.65, r=0.7, z=1)
        text(lab_r, yy + 1.75, lab, size=5.0, weight="bold" if ic else "normal",
             color=S.INK if ic else S.INK2, ha="right")
        for s_, cx, _ in charts:
            v = float(seg[(prog, s_)]["pct"])
            ax.add_patch(Rectangle((cx, yy + 0.25), BWID, 1.65, fc="#E9EBEF", ec="none", zorder=2))
            ax.add_patch(Rectangle((cx, yy + 0.25), BWID * v / 100.0, 1.65, fc=c, ec="none", zorder=3))
            text(cx + BWID + 0.7, yy + 1.75, "%.0f" % v if v else "0", size=5.0,
                 weight="bold" if k == 0 else "normal",
                 color=S.INK if k == 0 else S.INK2)
            ROWS.append(("g", "gsh (18 structures) | %s | segment %s, reference pairs recovered (%%)" % (prog, s_),
                         v, "", "", bf("gsh_segments.tsv"),
                         "%s of %s pairs" % (seg[(prog, s_)]["pairs_found"], seg[(prog, s_)]["pairs"])))
        text(x0 + CW - 2.2, yy + 1.75, "%.1f" % float(gsp[prog]["sp_pct"]), size=5.0, ha="right",
             weight="bold" if k == 0 else "normal", color=S.INK if k == 0 else S.INK2)
        ROWS.append(("g", "gsh (18 structures) | %s | all reference pairs recovered (%%)" % prog,
                     float(gsp[prog]["sp_pct"]), "", "", os.path.join(S.ROOT, gsp[prog]["benchmark_file"]),
                     "family gsh, column sp_fwd"))
    return y0 + CH
