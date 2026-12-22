#!/usr/bin/env python3
"""Watermark-free PyMOL 3.1.0 renders for Main Fig. 6a-c comparing Foldseek-Multimer (FS-MM) vs ICARUS2 multi-group.

Run inside open-source PyMOL 3.1.0:
    FIG_SRC_DIR=paper/figures \
      pymol -cq fig6_render_fsmm.py

For each showcase complex pair (a: ATCase 1RAB vs 8ATC; b: Group II chaperonin 3IYF vs 3LOS;
c: GroEL / GroEL-GroES 1OEL vs 1AON):
  - Places complex 1 (`q_fsmm`) onto fixed complex 2 (`tgt`, grey) using Foldseek-Multimer's exact
    winning assignment (`assign 0`) from `data/v221_timing/M/out/pairs_moves/raw.tar.gz` (`raw/fsmm/*.res_report`).
    In Foldseek-Multimer `res_report`, `X_query ≈ Y_target @ U.T + T`, so placing query onto fixed target is
    `X_on_target = (X_query - T) @ U`, i.e., column-vector rotation `R = U.T` and translation `t = -U.T @ T`.
  - Colours chains paired by FS-MM in their rigid-group colours (matching the right-hand ICARUS2 panel subunit
    for subunit) and chains left unaligned by FS-MM (14/16 chains in chaperonin; 7/14 cis-ring chains in GroEL)
    in soft rose-pink (`#DEA3A3`) so dropped subunits are immediately distinguishable.
  - Renders both `<name>_fsmm.png` and `<name>_groups.png` under one shared camera view (`tgt or q_fsmm or q_groups`)
    into `paper/figures/fig6_build/`.
"""
import os
import tarfile

import numpy as np
from pymol import cmd

HERE = os.environ.get("FIG_SRC_DIR", os.path.dirname(os.path.abspath(__file__)))
OUT_BASE = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.environ.get("ICARUS_BENCHMARK_ROOT", os.path.join(HERE, "..", "..")))
BUILD = os.path.join(HERE, "fig6_build")
os.makedirs(BUILD, exist_ok=True)

PDB_DIR = os.path.join(ROOT, "data", "multimer", "sets", "moves", "pdb")
M_FIG = os.path.join(ROOT, "data", "multimer", "examples", "fig")
RAW_TAR = os.path.join(ROOT, "data", "v221_timing", "M", "out", "pairs_moves", "raw.tar.gz")

GREY = (0.80, 0.80, 0.78)
DROPPED = (0.88, 0.66, 0.66)  # #E0A8A8 unaligned / dropped chains in FS-MM
COLOURS = [
    "#1b9e77", "#e6ab02", "#7570b3", "#a6352b", "#66a61e", "#a6761d",
    "#1f9bb5", "#4d4d8f", "#b3589a", "#8fbf4f", "#2f7f6f", "#d9c35a",
]


def rgb(h):
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5))


def load_fsmm_best(tf, code1, code2):
    """Return (ttt_matrix_4x4, paired_query_chains_set) for Foldseek-Multimer's top complexqtmscore assignment."""
    rep_text = tf.extractfile(f"raw/fsmm/{code1}__{code2}.res_report").read().decode().splitlines()
    best_cols = max((line.split("\t") for line in rep_text if line.strip()), key=lambda c: float(c[4]))
    q_chains = set(best_cols[2].split(","))
    u_mat = np.array(list(map(float, best_cols[6].split(",")))).reshape(3, 3)
    t_vec = np.array(list(map(float, best_cols[7].split(","))))
    # Place query onto fixed target: x_col_new = U.T @ (x_col - T) = U.T @ x_col - U.T @ T
    r_mat = u_mat.T
    tr_vec = -r_mat @ t_vec
    ttt = [
        float(r_mat[0, 0]), float(r_mat[0, 1]), float(r_mat[0, 2]), float(tr_vec[0]),
        float(r_mat[1, 0]), float(r_mat[1, 1]), float(r_mat[1, 2]), float(tr_vec[1]),
        float(r_mat[2, 0]), float(r_mat[2, 1]), float(r_mat[2, 2]), float(tr_vec[2]),
        0.0, 0.0, 0.0, 1.0,
    ]
    return ttt, q_chains, float(best_cols[4]), float(best_cols[5])


def render_blob_pair(tf, name, code1, code2, turn_spec, width=1800, height=1500):
    q_pdb = os.path.join(PDB_DIR, f"{code1}.pdb")
    t_pdb = os.path.join(PDB_DIR, f"{code2}.pdb")
    g_pdb = os.path.join(M_FIG, f"{name}_groups.pdb")
    ttt_fs, paired_q_chains, qtm, ttm = load_fsmm_best(tf, code1, code2)
    print(f"[{name}] FS-MM paired query chains ({len(paired_q_chains)}): {sorted(paired_q_chains)} (qTM={qtm:.4f}, tTM={ttm:.4f})")

    cmd.reinitialize()
    cmd.load(t_pdb, "tgt")
    cmd.load(g_pdb, "q_groups")
    cmd.load(q_pdb, "q_fsmm")
    cmd.transform_selection("q_fsmm", ttt_fs, homogenous=1)
    cmd.remove("not polymer")
    cmd.remove("hydro")

    # Transfer rigid-group segment labels G1, G2, ... from q_groups onto q_fsmm
    group = {}
    cmd.iterate("q_groups and name CA", "group[(chain, resi)] = segi", space={"group": group})
    cmd.alter("q_fsmm", 'segi = group.get((chain, resi), "G1")', space={"group": group})
    g_names = sorted(set(group.values()), key=lambda s: int(s[1:]) if s[1:].isdigit() else 0)

    cmd.hide("everything")
    cmd.set_color("c2", GREY)
    cmd.set_color("c_drop", DROPPED)
    for k, _g in enumerate(g_names):
        cmd.set_color(f"g{k}", rgb(COLOURS[k % len(COLOURS)]))

    # Smooth Gaussian envelope blobs (identical to research/multimer/render_pair.py --style blob --no-outline)
    blob_res = 7.0
    level = 1.0
    inside = 2.2
    cmd.set("gaussian_resolution", blob_res)
    cmd.alter("all", "b = 30.0")

    for c in cmd.get_chains("tgt"):
        cmd.map_new(f"mt_{c}", "gaussian", 1.5, f"tgt and chain {c}", 8)
        cmd.isosurface(f"st_{c}", f"mt_{c}", level * inside)
        cmd.color("c2", f"st_{c}")

    shown = {"fsmm": [], "groups": []}
    # Right panel (ICARUS2 rigid groups): every group & chain coloured by rigid group
    for k, g in enumerate(g_names):
        for c in cmd.get_chains(f"q_groups and segi {g}"):
            sname = f"sg_{k}_{c}"
            cmd.map_new(f"mg_{k}_{c}", "gaussian", 1.5, f"q_groups and segi {g} and chain {c}", 8)
            cmd.isosurface(sname, f"mg_{k}_{c}", level)
            cmd.color(f"g{k}", sname)
            shown["groups"].append(sname)

    # Left panel (FS-MM): chains paired by FS-MM coloured by group; chains missed/unaligned by FS-MM in soft pink
    for k, g in enumerate(g_names):
        for c in cmd.get_chains(f"q_fsmm and segi {g}"):
            sname = f"sf_{k}_{c}"
            cmd.map_new(f"mf_{k}_{c}", "gaussian", 1.5, f"q_fsmm and segi {g} and chain {c}", 8)
            cmd.isosurface(sname, f"mf_{k}_{c}", level)
            if c in paired_q_chains:
                cmd.color(f"g{k}", sname)
            else:
                cmd.color("c_drop", sname)
                cmd.set("transparency", 0.30, sname)
            shown["fsmm"].append(sname)

    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)
    cmd.set("orthoscopic", 1)
    cmd.set("ray_trace_mode", 0)
    cmd.set("ray_shadows", 0)
    cmd.set("ambient", 0.5)
    cmd.set("direct", 0.45)
    cmd.set("specular", 0)
    cmd.set("depth_cue", 0)
    cmd.set("antialias", 2)
    cmd.set("hash_max", 220)

    cmd.viewport(width, height)
    cmd.orient("tgt")
    for t in filter(None, turn_spec.split(",")):
        axis_name, deg = t.split(":")
        cmd.turn(axis_name, float(deg))
    cmd.zoom("tgt or q_fsmm or q_groups", buffer=1.0, complete=1)

    for mode in ("fsmm", "groups"):
        for m_all in shown.values():
            for s in m_all:
                cmd.disable(s)
        for s in shown[mode]:
            cmd.enable(s)
        out_png = os.path.join(BUILD, f"{name}_{mode}.png")
        cmd.png(out_png, width=width, height=height, dpi=600, ray=1)
        print(f"  wrote {out_png}")


def main():
    with tarfile.open(RAW_TAR, "r:gz") as tf:
        render_blob_pair(tf, "atcase", "1rab_1", "8atc_1", "x:90")
        render_blob_pair(tf, "chaperonin", "3iyf_1", "3los_1", "x:90,z:90")
        render_blob_pair(tf, "groel", "1oel_1", "1aon_1", "x:90,z:90")


main()
