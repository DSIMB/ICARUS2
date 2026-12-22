"""Watermark-free PyMOL 3.1.0 renders for Main Fig. 6d: Circularly permuted hexamers CcmK2 (2A1B) vs PduU (3CGI).

Run inside open-source PyMOL 3.1.0:
    FIG_SRC_DIR=paper/figures \
      pymol -cq fig6_render_ccmk.py

Generates matched-view 6-chain hexamer renders in paper/figures/fig6_build/:
  - ccmk_pduu_fsmm.png  : Foldseek-Multimer (FS-MM) superposition (TM 0.56):
                          FS-MM-aligned core residues (CcmK2 5-74) in cobalt blue;
                          unaligned circularly permuted C-seg (75-94) in soft rose-pink.
  - ccmk_pduu_perm.png  : ICARUS2 permuted superposition (TM 0.82):
                          core (3-69) in cobalt blue + permuted C-seg (70-94 -> PduU 18-41) in vivid orange
                          across all 6 subunits of the hexamer.
"""
import json
import os
import tarfile

import numpy as np
from pymol import cmd

HERE = os.environ.get("FIG_SRC_DIR", os.getcwd())
OUT_BASE = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.environ.get("ICARUS_BENCHMARK_ROOT", os.path.join(HERE, "..", "..")))
BUILD = os.path.join(HERE, "fig6_build")
os.makedirs(BUILD, exist_ok=True)

PDB_Q = os.path.join(ROOT, "data", "multimer", "sets", "moves", "pdb", "2a1b_1.pdb")
PDB_T = os.path.join(ROOT, "data", "multimer", "sets", "moves", "pdb", "3cgi_1.pdb")
RAW_TAR = os.path.join(ROOT, "data", "v221_timing", "M", "out", "pairs_moves", "raw.tar.gz")

# Harmonized Nature Biotechnology palette (matching Figs. 1 & 2)
COBALT = [0.114, 0.373, 0.722]      # #1D5FB8  (aligned core)
ORANGE = [0.910, 0.376, 0.173]      # #E8602C  (aligned circularly permuted segment 70-94)
GREY_TGT = [0.80, 0.80, 0.79]       # #CCCBC9  (fixed PduU hexamer)
DROPPED = [0.87, 0.64, 0.64]        # #DEA3A3  (unaligned permuted segment in FS-MM)
TAIL = [0.86, 0.86, 0.86]           # #DBDBDB  (short unaligned termini)


def ttt(g):
    r, t = g["rotation"], g["translation"]
    return [r[0][0], r[0][1], r[0][2], t[0],
            r[1][0], r[1][1], r[1][2], t[1],
            r[2][0], r[2][1], r[2][2], t[2],
            0.0, 0.0, 0.0, 1.0]


def load_fsmm_ccmk(tf):
    """Extract Foldseek-Multimer's exact 4x4 transform and aligned query (chain, resi) set for 2a1b_1__3cgi_1."""
    rep_lines = tf.extractfile("raw/fsmm/2a1b_1__3cgi_1.res_report").read().decode().splitlines()
    best_cols = max((line.split("\t") for line in rep_lines if line.strip()), key=lambda c: float(c[4]))
    best_assign = best_cols[-1]
    u_mat = np.array(list(map(float, best_cols[6].split(",")))).reshape(3, 3)
    t_vec = np.array(list(map(float, best_cols[7].split(","))))
    r_mat = u_mat.T
    tr_vec = -r_mat @ t_vec
    ttt_fs = [
        float(r_mat[0, 0]), float(r_mat[0, 1]), float(r_mat[0, 2]), float(tr_vec[0]),
        float(r_mat[1, 0]), float(r_mat[1, 1]), float(r_mat[1, 2]), float(tr_vec[1]),
        float(r_mat[2, 0]), float(r_mat[2, 1]), float(r_mat[2, 2]), float(tr_vec[2]),
        0.0, 0.0, 0.0, 1.0,
    ]

    # Read exact 1-based residue indices aligned by FS-MM from 2a1b_1.pdb CA list + raw/fsmm/2a1b_1__3cgi_1.res
    ca_by_chain = {}
    with open(PDB_Q) as f:
        last = None
        for line in f:
            if line.startswith("ATOM") and line[12:16] == " CA ":
                key = (line[21], line[22:27])
                if key == last:
                    continue
                last = key
                rid = line[22:26].strip() + (line[26] if line[26] != " " else "")
                ca_by_chain.setdefault(line[21], []).append(rid)

    aligned_q = set()
    res_lines = tf.extractfile("raw/fsmm/2a1b_1__3cgi_1.res").read().decode().splitlines()
    for line in res_lines:
        cols = line.split("\t")
        if cols[8] != best_assign:
            continue
        qch = cols[0].rsplit("_", 1)[1]
        i = int(cols[2]) - 1
        for c1, c2 in zip(cols[6], cols[7]):
            if c1 != "-" and c2 != "-":
                aligned_q.add((qch, ca_by_chain[qch][i]))
            i += c1 != "-"
    return ttt_fs, aligned_q


USALIGN_TXT = os.path.join(BUILD, "usalign_2a1b_3cgi.txt")
USALIGN_MAT = os.path.join(BUILD, "usalign_2a1b_3cgi.mat")
# Made with the benchmark's own command plus -m (same TM-score 0.68187 and 456 aligned residues as the archived run):
#   data/tools/USalign 2a1b_1.pdb 3cgi_1.pdb -mm 1 -ter 0 -mol prot -m usalign_2a1b_3cgi.mat


def load_usalign_ccmk():
    """US-align's exact transform (Structure_1 = CcmK2 onto Structure_2 = PduU) and aligned query (chain, resi) set."""
    rows = [l.split() for l in open(USALIGN_MAT) if l[:1] in "012" and len(l.split()) == 5]
    t = np.array([float(r[1]) for r in rows[:3]])
    u = np.array([[float(x) for x in r[2:]] for r in rows[:3]])
    ttt_us = [u[0, 0], u[0, 1], u[0, 2], t[0], u[1, 0], u[1, 1], u[1, 2], t[1],
              u[2, 0], u[2, 1], u[2, 2], t[2], 0.0, 0.0, 0.0, 1.0]
    ca_by_chain, order = {}, []
    with open(PDB_Q) as f:
        last = None
        for line in f:
            if line.startswith("ATOM") and line[12:16] == " CA ":
                key = (line[21], line[22:27])
                if key == last:
                    continue
                last = key
                if line[21] not in ca_by_chain:
                    order.append(line[21])
                ca_by_chain.setdefault(line[21], []).append(line[22:26].strip() + (line[26] if line[26] != " " else ""))
    lines = open(USALIGN_TXT).read().splitlines()
    i0 = next(i for i, l in enumerate(lines) if l.startswith('(":" denotes'))
    s1, s2 = lines[i0 + 1], lines[i0 + 3]
    aligned_q = set()
    for ch, a1, a2 in zip(order, s1.split("*"), s2.split("*")):
        k = 0
        for c1, c2 in zip(a1, a2):
            if c1 != "-":
                if c2 != "-":
                    aligned_q.add((ch, ca_by_chain[ch][k]))
                k += 1
        assert k == len(ca_by_chain[ch]), (ch, k, len(ca_by_chain[ch]))
    return ttt_us, aligned_q


def style():
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)
    cmd.set("orthoscopic", 1)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_highlight_color", -1)
    cmd.set("cartoon_loop_radius", 0.34)
    cmd.set("cartoon_oval_length", 1.35)
    cmd.set("cartoon_oval_width", 0.38)
    cmd.set("cartoon_rect_length", 1.45)
    cmd.set("cartoon_rect_width", 0.38)
    cmd.set("cartoon_discrete_colors", 1)
    cmd.set("ray_trace_mode", 1)
    cmd.set("ray_trace_color", "0x555450")
    cmd.set("ray_trace_gain", 0.04)
    cmd.set("antialias", 2)
    cmd.set("light_count", 1)
    cmd.set("ambient", 0.60)
    cmd.set("direct", 0.44)
    cmd.set("reflect", 0.0)
    cmd.set("specular", 0)
    cmd.set("ray_shadows", 0)
    cmd.set("depth_cue", 0)
    cmd.set("fog", 0)


def render_ccmk_pduu():
    with tarfile.open(RAW_TAR, "r:gz") as tf:
        doc = json.load(tf.extractfile("raw/icarus/2a1b_1__3cgi_1.json"))
        ttt_fs, aligned_fs = load_fsmm_ccmk(tf)
    ttt_us, aligned_us = load_usalign_ccmk()
    print(f"[ccmk] US-align aligned residues across 6 chains: {len(aligned_us)}")
    assert len(aligned_us) == 456

    print(f"[ccmk] FS-MM aligned residue pairs across 6 chains: {len(aligned_fs)}")

    cmd.reinitialize()
    style()
    cmd.load(PDB_T, "pduu")
    cmd.load(PDB_Q, "ccmk_fsmm")
    cmd.load(PDB_Q, "ccmk_perm")
    cmd.load(PDB_Q, "ccmk_us")
    cmd.transform_selection("ccmk_us", ttt_us, homogenous=1)
    cmd.transform_selection("ccmk_fsmm", ttt_fs, homogenous=1)
    cmd.transform_selection("ccmk_perm", ttt(doc["permuted"]["groups"][0]), homogenous=1)
    cmd.remove("not polymer or hydro")
    cmd.hide("everything")
    cmd.dss()
    cmd.show("cartoon")

    cmd.set_color("c_tgt", GREY_TGT)
    cmd.set_color("c_core", COBALT)
    cmd.set_color("c_perm", ORANGE)
    cmd.set_color("c_drop", DROPPED)
    cmd.set_color("c_tail", TAIL)

    # Fixed PduU hexamer in soft translucent grey
    cmd.color("c_tgt", "pduu")
    cmd.set("cartoon_transparency", 0.55, "pduu")

    # FS-MM superposition: mark exact FS-MM-aligned residues via occupancy q=1.0
    cmd.color("c_tail", "ccmk_fsmm")
    cmd.set("cartoon_transparency", 0.72, "ccmk_fsmm")
    cmd.color("c_drop", "ccmk_fsmm and resi 70-94")
    cmd.set("cartoon_transparency", 0.48, "ccmk_fsmm and resi 70-94")
    cmd.alter("ccmk_fsmm", "q = 1.0 if (chain, resi) in aligned_fs else 0.0", space={"aligned_fs": aligned_fs})
    cmd.color("c_core", "ccmk_fsmm and q > 0.5")
    cmd.set("cartoon_transparency", 0.0, "ccmk_fsmm and q > 0.5")

    # US-align superposition: same colouring rule as FS-MM (aligned residues cobalt, permuted segment pink if unaligned)
    cmd.color("c_tail", "ccmk_us")
    cmd.set("cartoon_transparency", 0.72, "ccmk_us")
    cmd.color("c_drop", "ccmk_us and resi 70-94")
    cmd.set("cartoon_transparency", 0.48, "ccmk_us and resi 70-94")
    cmd.alter("ccmk_us", "q = 1.0 if (chain, resi) in aligned_us else 0.0", space={"aligned_us": aligned_us})
    cmd.color("c_core", "ccmk_us and q > 0.5")
    cmd.set("cartoon_transparency", 0.0, "ccmk_us and q > 0.5")

    # ICARUS2 permuted superposition: all 6 cores (3-69) opaque cobalt + all 6 permuted arms (70-94) opaque vivid orange
    cmd.color("c_tail", "ccmk_perm")
    cmd.set("cartoon_transparency", 0.72, "ccmk_perm")
    cmd.color("c_core", "ccmk_perm and resi 3-69")
    cmd.set("cartoon_transparency", 0.0, "ccmk_perm and resi 3-69")
    cmd.color("c_perm", "ccmk_perm and resi 70-94")
    cmd.set("cartoon_transparency", 0.0, "ccmk_perm and resi 70-94")

    cmd.orient("pduu")
    v_mat = np.array(cmd.get_view()[:9]).reshape(3, 3)
    xyz_perm = np.array([a.coord for a in cmd.get_model("ccmk_perm and name CA and resi 70-94").atom])
    xyz_core = np.array([a.coord for a in cmd.get_model("ccmk_perm and name CA and resi 3-69").atom])
    dz_t = ((xyz_perm.mean(axis=0) - xyz_core.mean(axis=0)) @ v_mat)[2]
    if dz_t < 0:
        cmd.turn("y", 180)
    cmd.turn("x", 18)
    cmd.zoom("pduu or ccmk_fsmm or ccmk_perm", 1.0)

    W, H = 1800, 1600
    cmd.disable("ccmk_perm")
    cmd.disable("ccmk_us")
    cmd.enable("ccmk_fsmm")
    cmd.ray(W, H)
    cmd.png(os.path.join(BUILD, "ccmk_pduu_fsmm.png"), dpi=600)

    cmd.disable("ccmk_fsmm")
    cmd.enable("ccmk_us")
    cmd.ray(W, H)
    cmd.png(os.path.join(BUILD, "ccmk_pduu_usalign.png"), dpi=600)
    cmd.disable("ccmk_us")

    cmd.disable("ccmk_fsmm")
    cmd.enable("ccmk_perm")
    cmd.ray(W, H)
    cmd.png(os.path.join(BUILD, "ccmk_pduu_perm.png"), dpi=600)
    print("Rendered Fig 6d hexamers (FS-MM & ICARUS2 permuted) successfully:", BUILD)


render_ccmk_pduu()
