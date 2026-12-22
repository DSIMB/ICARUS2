"""PyMOL renders for Figure 5f,g (v2.21.0): protein kinases and glutathione synthetases.

Run inside open-source PyMOL 3.1.0 (no watermark), after fig5_examples_data.py:
    FIG_SRC_DIR=$PWD pymol -cq fig5_render_examples.py
Writes paper/figures/fig5_build/kinase_{icarus,foldmason,usalign}.png (cAMP-dependent protein kinase,
1cdk chain A, coloured by the share of the reference pairs of each residue each program recovers, running mean
of 9 residues weighted by pairs, as the profile), gsh_{human,ecoli}.png (the two enzymes as `icarus msa --method star` superposes them, coloured
by segment) and gsh_markers.tsv (pixel positions of the chain ends).
"""
import csv
import os
import re

import numpy as np
from pymol import cmd

os.environ["FIG_RENDER_LIB"] = "1"
HERE = os.environ.get("FIG_SRC_DIR", os.getcwd())
_src = open(os.path.join(HERE, "fig1_render_v221.py")).read()
exec(_src.split("def render_fig1")[0])     # style(), color(), palette, marker_pixels
HERE = os.environ.get("FIG_SRC_DIR", os.getcwd())
B5 = os.path.join(HERE, "fig5_build")
ROOT = os.path.abspath(os.environ.get("ICARUS_BENCHMARK_ROOT", os.path.join(HERE, "..", "..")))

KEPT = [0.078, 0.541, 0.345]      # #148A58 emerald green: 100% reference pairs recovered
MID = [0.957, 0.910, 0.757]       # #F4E8C1 warm cream: 85% midpoint across [70%, 100%]
LOST = [0.812, 0.176, 0.153]      # #CF2D27 crimson red: <=70% reference pairs recovered
NOREF = [0.925, 0.925, 0.918]     # #ECECEA off-white: residues in <8 of 15 structures
W, H = 1800, 1800


def recovery_rgb(f):
    """3-stop red (<=70%) -> warm cream (85%) -> emerald green (100%) ramp."""
    f = max(0.70, min(1.0, float(f)))
    if f <= 0.85:
        t = (f - 0.70) / 0.15
        return [LOST[i] + (MID[i] - LOST[i]) * t for i in range(3)]
    t = (f - 0.85) / 0.15
    return [MID[i] + (KEPT[i] - MID[i]) * t for i in range(3)]


def lobes_up(obj, top_sel, bottom_sel):
    """Rotate the view so that top_sel sits above bottom_sel and the two are seen side-on."""
    ct = np.array([a.coord for a in cmd.get_model("%s and name CA and %s" % (obj, top_sel)).atom]).mean(axis=0)
    cb = np.array([a.coord for a in cmd.get_model("%s and name CA and %s" % (obj, bottom_sel)).atom]).mean(axis=0)
    v = (ct - cb) / np.linalg.norm(ct - cb)
    cmd.orient(obj)
    base = cmd.get_view()
    best = None
    for ay in range(-180, 180, 10):
        for ax_ in range(-90, 91, 10):
            cmd.set_view(base)
            cmd.turn("y", ay)
            cmd.turn("x", ax_)
            Rv = np.array(cmd.get_view()[:9]).reshape(3, 3)
            c = v @ Rv                      # model vector in camera axes
            xyz = np.array([a.coord for a in cmd.get_model("%s and name CA" % obj).atom]) @ Rv
            depth = xyz[:, 2].std()         # a flat view shows more of the fold
            score = c[1] - 0.5 * abs(c[2]) - 0.02 * depth
            if best is None or score > best[0]:
                best = (score, ay, ax_)
    cmd.set_view(base)
    cmd.turn("y", best[1])
    cmd.turn("x", best[2])
    Rv = np.array(cmd.get_view()[:9]).reshape(3, 3)
    c = v @ Rv
    cmd.turn("z", -np.degrees(np.arctan2(c[0], c[1])))
    return best


# ------------------------------------------------------------------ f: protein kinases
def render_kinase():
    rows = list(csv.DictReader(open(os.path.join(B5, "kinase_pka_residue.tsv")), delimiter="\t"))
    cmd.reinitialize()
    style()
    cmd.load(os.path.join(ROOT, "data/msta/final/inputs/moved/homstrad/kinase/pdbs/1cdka.pdb"), "pka")
    cmd.remove("hydro or not polymer")
    cmd.alter("pka", "resi=str(int(resi)+7)")        # PDB numbering of 1cdk (file residue i = PDB residue i + 7)
    cmd.sort()
    cmd.dss("pka")
    cmd.hide("everything")
    cmd.show("cartoon", "pka")
    lobes_up("pka", "resi 40-120", "resi 128-300")
    cmd.turn("y", float(os.environ.get("KIN_TURN_Y", "0")))
    cmd.zoom("pka", 2.0, complete=1)
    v = list(cmd.get_view())             # zoom leaves this view about three times too wide: bring the camera closer
    d = v[11] * (1 - 0.30)
    v[11] -= d
    v[15] += d
    v[16] += d
    cmd.set_view(v)
    color("c_noref", NOREF)
    for prog, tag in (("ICARUS", "icarus"), ("FoldMason", "foldmason"), ("US-align -mm 4", "usalign")):
        res = [int(r["pka_residue"]) for r in rows]
        # judged: residues whose reference column holds at least 8 of the 15 structures (7 pairs or more)
        frac = {int(r["pka_residue"]): (float(r[prog + "|found"]), float(r["pairs"])) for r in rows
                if int(r["pairs"]) >= 7}
        res = [r for r in res if r in frac]
        cmd.color("c_noref", "pka")
        for r in res:
            win = [frac[k] for k in range(r - 4, r + 5) if k in frac]      # as the profile: 9 residues, by pairs
            f = sum(w[0] for w in win) / sum(w[1] for w in win)
            rgb = recovery_rgb(f)
            cmd.set_color("c_%d" % r, rgb)
            cmd.color("c_%d" % r, "pka and resi %d" % r)
        cmd.ray(W, H)
        cmd.png(os.path.join(B5, "kinase_%s.png" % tag), dpi=600)
        print("kinase render", tag)


# ------------------------------------------------------------------ g: glutathione synthetases
def split_models(path, want, out_dir):
    name_of = {}
    for line in open(path):
        m = re.match(r"REMARK model (\d+) = (\S+):", line)
        if m:
            name_of[int(m.group(1))] = m.group(2)
        if line.startswith("MODEL"):
            break
    out, cur = {}, None
    for line in open(path):
        if line.startswith("MODEL"):
            cur = name_of[int(line.split()[1])]
            if cur in want:
                out[cur] = []
        elif line.startswith("ATOM") and cur in out:
            out[cur].append(line)
    paths = {}
    for n, lines in out.items():
        paths[n] = os.path.join(out_dir, "gsh_%s_placed.pdb" % n)
        open(paths[n], "w").write("".join(lines) + "END\n")
    return paths


def render_gsh():
    col = {(r["protein"], r["segment"]): r for r in csv.DictReader(open(os.path.join(B5, "gsh_colour.tsv")), delimiter="\t")}
    hA1 = int(col[("GSHB_HUMAN", "A")]["ref_last_resid"])
    hB0 = int(col[("GSHB_HUMAN", "B")]["ref_first_resid"])
    eB1 = int(col[("GSHB_ECOLI", "B")]["ref_last_resid"])
    eA0 = int(col[("GSHB_ECOLI", "A")]["ref_first_resid"])
    hcut, ecut = (hA1 + hB0) // 2, (eB1 + eA0) // 2
    sup = os.path.join(ROOT, "data/v221_rerun/msa/fig5_examples/gsh_star/msa.pdb")
    paths = split_models(sup, {"GSHB_HUMAN", "GSHB_ECOLI"}, B5)
    cmd.reinitialize()
    style()
    cmd.load(paths["GSHB_HUMAN"], "human")
    cmd.load(paths["GSHB_ECOLI"], "ecoli")
    cmd.remove("hydro")
    for o in ("human", "ecoli"):
        cmd.dss(o)
    cmd.hide("everything")
    cmd.show("cartoon")
    color("c_A", [0.890, 0.627, 0.031])     # #E3A008 amber: aligned Segment A
    color("c_B", [0.494, 0.435, 0.659])     # #7E6FA8 purple: aligned Segment B
    color("c_MISS", [0.875, 0.439, 0.439])  # #DF7070 soft red/pink: unaligned Segment A
    color("c_REF", [0.76, 0.77, 0.79])      # #C2C4C9 translucent grey Human reference
    cmd.color("c_REF", "human")
    cmd.set("cartoon_transparency", 0.52, "human")
    cmd.set("cartoon_transparency", 0.0, "ecoli")
    cmd.orient("human or ecoli")
    cmd.turn("y", float(os.environ.get("GSH_TURN_Y", "15")))
    cmd.turn("x", float(os.environ.get("GSH_TURN_X", "0")))
    cmd.zoom("human or ecoli", 0.4, complete=1)
    with open(os.path.join(B5, "gsh_cuts.tsv"), "w") as f:
        f.write("protein\tlast_resid_of_first_segment\nGSHB_HUMAN\t%d\nGSHB_ECOLI\t%d\n" % (hcut, ecut))

    # 1. Collinear MSA view (FoldMason): Segment B aligned (purple), permuted Segment A unaligned (pink/red)
    cmd.color("c_B", "ecoli and resi -%d" % ecut)
    cmd.color("c_MISS", "ecoli and resi %d-" % (ecut + 1))
    cmd.enable("human")
    cmd.enable("ecoli")
    cmd.ray(W, H)
    cmd.png(os.path.join(B5, "gsh_sup_collinear.png"), dpi=600)
    print("gsh render sup_collinear")

    # 2. ICARUS2 --method star view: both Segment B (purple) and permuted Segment A (amber) aligned
    cmd.color("c_B", "ecoli and resi -%d" % ecut)
    cmd.color("c_A", "ecoli and resi %d-" % (ecut + 1))
    cmd.ray(W, H)
    cmd.png(os.path.join(B5, "gsh_sup_star.png"), dpi=600)
    print("gsh render sup_star")


which = os.environ.get("FIG5_RENDER", "kinase,gsh")
if "kinase" in which:
    render_kinase()
if "gsh" in which:
    render_gsh()
