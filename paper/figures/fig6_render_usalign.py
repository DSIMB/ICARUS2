#!/usr/bin/env python3
"""Watermark-free PyMOL 3.1.0 renders for Main Fig. 6a-c comparing US-align (-mm 1) vs ICARUS2 multi-group.

Run inside open-source PyMOL 3.1.0:
    FIG_SRC_DIR=paper/figures pymol -cq fig6_render_usalign.py

For each showcase complex pair (a: ATCase 1RAB vs 8ATC; b: Group II chaperonin 3IYF vs 3LOS;
c: GroEL / GroEL-GroES 1OEL vs 1AON):
  - Extracts the exact US-align (-mm 1 -ter 0 -mol prot) residue-to-residue mapping and `<5 Å` (`:`) vs
    `≥5 Å` (`.`) labels from `data/v221_timing/M/out/pairs_moves/raw.tar.gz` (`raw/usalign/*.txt`).
  - Fits the exact TM-score-maximizing rigid superposition placing complex 1 onto fixed complex 2
    (verified to 0.00000 TM-score against `usalign.tsv` / `raw/usalign/*.txt`).
  - Colours US-align aligned core residues (`<5 Å`, `:`) in opaque slate-teal (`#2A7B88`) and displaced
    (`≥5 Å`, `.`) or unaligned residues in translucent coral-pink (`#DE8A8A`, transparency 0.25),
    matching the visual logic of Fig. 6d (`fig6_render_ccmk.py`) while keeping fixed complex 2 in grey
    and right-hand ICARUS2 rigid groups in their multi-group palette.
  - Renders `<name>_usalign.png` and `<name>_groups.png` under one shared camera view
    (`tgt or q_usalign or q_groups`) into `paper/figures/fig6_build/`.
"""
import os
import re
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
US_CORE = (0.165, 0.482, 0.533)    # #2A7B88 slate-teal (<5 A aligned core in US-align)
US_DISP = (0.871, 0.541, 0.541)    # #DE8A8A coral-pink (>=5 A displaced or unaligned in US-align)
COLOURS = [
    "#1b9e77", "#e6ab02", "#7570b3", "#a6352b", "#66a61e", "#a6761d",
    "#1f9bb5", "#4d4d8f", "#b3589a", "#8fbf4f", "#2f7f6f", "#d9c35a",
]


def rgb(h):
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5))


def read_ca(pdb_path):
    by_ch, order = {}, []
    last = None
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16] == " CA ":
                key = (line[21], line[22:27])
                if key == last:
                    continue
                last = key
                ch = line[21]
                if ch not in by_ch:
                    order.append(ch)
                rid = line[22:26].strip() + (line[26] if line[26] != " " else "")
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
                by_ch.setdefault(ch, []).append((rid, xyz))
    return order, by_ch


def _wkabsch(P, Q, w):
    W = w / np.sum(w)
    cp = W @ P
    cq = W @ Q
    Pc = P - cp
    Qc = Q - cq
    H = (Pc * W[:, None]).T @ Qc
    U, _S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    Rm = Vt.T @ D @ U.T
    t = cq - Rm @ cp
    return Rm, t


def fit_tm_kabsch(P, Q, L_norm, colon_mask, n_iter=60):
    d0 = max(0.5, 1.24 * (max(L_norm, 16) - 15) ** (1.0 / 3.0) - 1.8)
    best_tm, best_R, best_t = -1.0, np.eye(3), np.zeros(3)
    for w0 in (np.ones(len(P)), colon_mask.astype(float) + 1e-4):
        w = w0.copy()
        for _ in range(n_iter):
            Rm, tv = _wkabsch(P, Q, w)
            d2 = np.sum((P @ Rm.T + tv - Q) ** 2, axis=1)
            tm = float(np.sum(1.0 / (1.0 + d2 / (d0 * d0))) / L_norm)
            if tm > best_tm:
                best_tm, best_R, best_t = tm, Rm.copy(), tv.copy()
            w = 1.0 / ((1.0 + d2 / (d0 * d0)) ** 2)
    return best_tm, best_R, best_t


def load_usalign_pair(tf, code1, code2):
    """Return (ttt_4x4, core_lt5_set, ref_tm_small, fit_tm_small, n_lt5, n_aln)."""
    txt = tf.extractfile(f"raw/usalign/{code1}__{code2}.txt").read().decode()
    m1 = re.search(r"Name of Structure_1:.*?\.pdb:([^\s(]+)", txt)
    m2 = re.search(r"Name of Structure_2:.*?\.pdb:([^\s(]+)", txt)
    ch1_ord = [s.split(",")[-1] if s else "" for s in m1.group(1).split(":")]
    ch2_ord = [s.split(",")[-1] if s else "" for s in m2.group(1).split(":")]
    l1 = int(re.search(r"Length of Structure_1:\s*(\d+)", txt).group(1))
    l2 = int(re.search(r"Length of Structure_2:\s*(\d+)", txt).group(1))
    tms = [float(x) for x in re.findall(r"TM-score=\s*([\d.]+)", txt)]
    ref_tm_small = tms[0] if l1 <= l2 else tms[1]
    L_small = min(l1, l2)

    lines = txt.splitlines()
    i0 = next(i for i, l in enumerate(lines) if "denotes residue pairs" in l)
    s1, mid, s2 = lines[i0 + 1], lines[i0 + 2], lines[i0 + 3]

    _, ca1 = read_ca(os.path.join(PDB_DIR, f"{code1}.pdb"))
    _, ca2 = read_ca(os.path.join(PDB_DIR, f"{code2}.pdb"))

    P, Q, colon_flags = [], [], []
    core_lt5 = set()
    for ch1, ch2, a1, am, a2 in zip(ch1_ord, ch2_ord, s1.split("*"), mid.split("*"), s2.split("*")):
        if not ch1 or not ch2:
            continue
        k1 = k2 = 0
        for x1, xm, x2 in zip(a1, am, a2):
            if x1 != "-" and x2 != "-":
                rid1, xyz1 = ca1[ch1][k1]
                _, xyz2 = ca2[ch2][k2]
                P.append(xyz1)
                Q.append(xyz2)
                is_lt5 = (xm == ":")
                colon_flags.append(is_lt5)
                if is_lt5:
                    core_lt5.add((ch1, rid1))
            if x1 != "-":
                k1 += 1
            if x2 != "-":
                k2 += 1
        assert k1 == len(ca1[ch1]) and k2 == len(ca2[ch2]), (code1, code2, ch1, k1, ch2, k2)

    P = np.array(P)
    Q = np.array(Q)
    colon_flags = np.array(colon_flags)
    fit_tm, Rm, tv = fit_tm_kabsch(P, Q, L_small, colon_flags)
    assert abs(fit_tm - ref_tm_small) < 5e-4, (code1, code2, fit_tm, ref_tm_small)

    ttt = [
        float(Rm[0, 0]), float(Rm[0, 1]), float(Rm[0, 2]), float(tv[0]),
        float(Rm[1, 0]), float(Rm[1, 1]), float(Rm[1, 2]), float(tv[1]),
        float(Rm[2, 0]), float(Rm[2, 1]), float(Rm[2, 2]), float(tv[2]),
        0.0, 0.0, 0.0, 1.0,
    ]
    return ttt, core_lt5, ref_tm_small, fit_tm, int(colon_flags.sum()), len(P)


def render_blob_pair(tf, name, code1, code2, turn_spec, width=1800, height=1500):
    q_pdb = os.path.join(PDB_DIR, f"{code1}.pdb")
    t_pdb = os.path.join(PDB_DIR, f"{code2}.pdb")
    g_pdb = os.path.join(M_FIG, f"{name}_groups.pdb")
    ttt_us, core_lt5, ref_tm, fit_tm, n_lt5, n_aln = load_usalign_pair(tf, code1, code2)
    print(f"[{name}] US-align: ref_TM={ref_tm:.5f} fit_TM={fit_tm:.5f} <5A={n_lt5}/{n_aln} ({100*n_lt5/n_aln:.1f}%)")

    cmd.reinitialize()
    cmd.load(t_pdb, "tgt")
    cmd.load(g_pdb, "q_groups")
    cmd.load(q_pdb, "q_usalign")
    cmd.transform_selection("q_usalign", ttt_us, homogenous=1)
    cmd.remove("not polymer")
    cmd.remove("hydro")

    # Group labels on q_groups for the right-hand panel
    group = {}
    cmd.iterate("q_groups and name CA", "group[(chain, resi)] = segi", space={"group": group})
    g_names = sorted(set(group.values()), key=lambda s: int(s[1:]) if s[1:].isdigit() else 0)

    # Mark exact <5 A US-align aligned core residues via segi (keep occupancy q=1.0 for Gaussian map_new!)
    cmd.alter("q_usalign", 'segi = "CORE" if (chain, resi) in core_lt5 else "DISP"', space={"core_lt5": core_lt5})

    cmd.hide("everything")
    cmd.set_color("c2", GREY)
    cmd.set_color("c_us_core", US_CORE)
    cmd.set_color("c_us_disp", US_DISP)
    for k, _g in enumerate(g_names):
        cmd.set_color(f"g{k}", rgb(COLOURS[k % len(COLOURS)]))

    # Smooth Gaussian envelope blobs (matching fig6_render_fsmm.py)
    blob_res = 7.0
    level = 1.0
    inside = 2.2
    cmd.set("gaussian_resolution", blob_res)
    cmd.alter("all", "b = 30.0")

    for c in cmd.get_chains("tgt"):
        cmd.map_new(f"mt_{c}", "gaussian", 1.5, f"tgt and chain {c}", 8)
        cmd.isosurface(f"st_{c}", f"mt_{c}", level * inside)
        cmd.color("c2", f"st_{c}")

    shown = {"usalign": [], "groups": []}
    # Right panel (ICARUS2 rigid groups): coloured by rigid group
    for k, g in enumerate(g_names):
        for c in cmd.get_chains(f"q_groups and segi {g}"):
            sname = f"sg_{k}_{c}"
            cmd.map_new(f"mg_{k}_{c}", "gaussian", 1.5, f"q_groups and segi {g} and chain {c}", 8)
            cmd.isosurface(sname, f"mg_{k}_{c}", level)
            cmd.color(f"g{k}", sname)
            shown["groups"].append(sname)

    # Left panel (US-align): per-chain <5 A core in opaque slate-teal, >=5 A / unaligned in translucent coral-pink
    for c in cmd.get_chains("q_usalign"):
        sel_core = f"q_usalign and chain {c} and segi CORE"
        if cmd.count_atoms(sel_core) > 0:
            sc_name = f"su_c_{c}"
            cmd.map_new(f"mu_c_{c}", "gaussian", 1.5, sel_core, 8)
            cmd.isosurface(sc_name, f"mu_c_{c}", level)
            if sc_name in cmd.get_names("objects"):
                cmd.color("c_us_core", sc_name)
                shown["usalign"].append(sc_name)
        sel_disp = f"q_usalign and chain {c} and segi DISP"
        if cmd.count_atoms(sel_disp) > 0:
            sd_name = f"su_d_{c}"
            cmd.map_new(f"mu_d_{c}", "gaussian", 1.5, sel_disp, 8)
            cmd.isosurface(sd_name, f"mu_d_{c}", level)
            if sd_name in cmd.get_names("objects"):
                cmd.color("c_us_disp", sd_name)
                cmd.set("transparency", 0.25, sd_name)
                shown["usalign"].append(sd_name)
    assert len(shown["usalign"]) > 0, f"No US-align surfaces built for {name}!"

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
    cmd.zoom("tgt or q_usalign or q_groups", buffer=1.0, complete=1)

    for mode in ("usalign", "groups"):
        for m_all in shown.values():
            for s in m_all:
                cmd.disable(s)
        for s in shown[mode]:
            cmd.enable(s)
        out_png = os.path.join(BUILD, f"{name}_{mode}.png")
        cmd.png(out_png, width=width, height=height, dpi=600, ray=1)
        print(f"  wrote {out_png}")


def main():
    only = os.environ.get("FIG6_CASE", "").strip()
    cases = [
        ("atcase", "1rab_1", "8atc_1", "x:90"),
        ("chaperonin", "3iyf_1", "3los_1", "x:90,z:90"),
        ("groel", "1oel_1", "1aon_1", "x:90,z:90"),
    ]
    with tarfile.open(RAW_TAR, "r:gz") as tf:
        for name, c1, c2, turn in cases:
            if only and name != only:
                continue
            render_blob_pair(tf, name, c1, c2, turn)


main()
