"""High-resolution PyMOL 3D superposition renders for the Giant Proteins Showcase.

Run with watermark-free open-source PyMOL:
    pymol -cq render_big_pymol.py

Generates transparent-background 300/600 DPI PNGs in research/big_proteins/renders/:
  - rnf213_icarus.png
  - dnapkcs_atm_rigid.png, dnapkcs_atm_icarus.png
  - prp8_rigid.png, prp8_icarus.png
  - piezo_rigid.png, piezo_icarus.png
"""
import json
import os
from pathlib import Path
import numpy as np
from pymol import cmd

ROOT = Path(os.environ.get("ICARUS_BENCHMARK_ROOT", os.getcwd()))
BASE = Path(os.environ.get("ICARUS_BIG_PROTEINS_DIR", ROOT / "research" / "big_proteins"))
STRUCTS = BASE / "structures"
RUNS = BASE / "runs"
OUT = BASE / "renders"
OUT.mkdir(parents=True, exist_ok=True)

# Exact harmonized Nature Biotechnology palette (matching Main Figs. 1, 2, 6)
COBALT = [0.114, 0.373, 0.722]      # #1D5FB8  primary body B1 / ICARUS2 signature
COBALT_L = [0.353, 0.573, 0.863]    # #5A92DC  secondary co-moving body
TEAL = [0.122, 0.580, 0.522]        # #1F9485  third body accent
ORANGE = [0.910, 0.376, 0.173]      # #E8602C  moved hinge/remodeled body B2
ROSE_MISS = [0.855, 0.440, 0.440]   # #DA7070  displaced body in rigid alignment
GREY = [0.760, 0.755, 0.745]        # #C2C1BE  fixed reference chain (translucent)
GHOST = [0.860, 0.855, 0.845]       # subtle unaligned/distant regions


def setup_style():
    """Crisp Nature-style flat outlined cartoon lighting (matching fig1/fig2_render_v221.py)."""
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_highlight_color", -1)
    cmd.set("cartoon_loop_radius", 0.45)
    cmd.set("cartoon_oval_length", 1.55)
    cmd.set("cartoon_oval_width", 0.46)
    cmd.set("cartoon_rect_length", 1.60)
    cmd.set("cartoon_rect_width", 0.46)
    cmd.set("cartoon_discrete_colors", 1)
    cmd.set("cartoon_gap_cutoff", 0)
    cmd.set("ray_trace_mode", 1)
    cmd.set("ray_trace_color", "0x4A4C52")
    cmd.set("ray_trace_gain", 0.03)
    cmd.set("antialias", 2)
    cmd.set("light_count", 1)
    cmd.set("ambient", 0.62)
    cmd.set("direct", 0.42)
    cmd.set("reflect", 0.0)
    cmd.set("specular", 0)
    cmd.set("ray_shadows", 0)
    cmd.set("depth_cue", 0)
    cmd.set("fog", 0)
    cmd.set("orthoscopic", 1)
    cmd.set("transparency_mode", 2)


def set_col(name, rgb):
    cmd.set_color(name, rgb)
    return name


def apply_transform(obj, M):
    """Apply 3x4 rigid transform M ([R | t]) to PyMOL object coordinates."""
    cmd.alter_state(
        1, obj,
        "(x,y,z)=(%r*x+%r*y+%r*z+%r, %r*x+%r*y+%r*z+%r, %r*x+%r*y+%r*z+%r)" % (
            M[0][0], M[0][1], M[0][2], M[0][3],
            M[1][0], M[1][1], M[1][2], M[1][3],
            M[2][0], M[2][1], M[2][2], M[2][3],
        ),
    )


def load_icarus_meta(pair_id):
    full = RUNS / pair_id / "icarus2" / "full_out"
    jf = next(full.glob("*.json"))
    d = json.loads(jf.read_text())
    moved_pdb = RUNS / pair_id / "icarus2" / "moved.pdb"
    return d, moved_pdb


def ca_centroid_sel(sel):
    m = cmd.get_model(f"({sel}) and name CA")
    pts = np.array([a.coord for a in m.atom])
    return pts.mean(axis=0)


def orient_hinge_view(fixed_obj, rigid_obj, icarus_obj, moved_sel_resi, prefer_wide=True):
    """Orient camera so the rigid->flexible displacement vector lies cleanly in the image plane,
    the molecule spans horizontally (wide aspect), and the moved body is unobstructed on screen.
    """
    cmd.orient(f"{fixed_obj} or {icarus_obj}")
    c_rig = ca_centroid_sel(f"{rigid_obj} and resi {moved_sel_resi}")
    c_flx = ca_centroid_sel(f"{icarus_obj} and resi {moved_sel_resi}")
    c_all = ca_centroid_sel(fixed_obj)
    disp = c_rig - c_flx
    disp_norm = np.linalg.norm(disp)
    v_disp = disp / max(disp_norm, 1e-6)
    v_out = (c_flx - c_all)
    v_out = v_out / max(np.linalg.norm(v_out), 1e-6)

    xyz_all = np.array([a.coord for a in cmd.get_model(f"{fixed_obj} and name CA").atom])
    xyz_all = xyz_all - xyz_all.mean(axis=0)

    base = cmd.get_view()
    best = None
    for ay in range(-180, 180, 20):
        for ax_ in range(-70, 71, 20):
            cmd.set_view(base)
            cmd.turn("y", ay)
            cmd.turn("x", ax_)
            Rv = np.array(cmd.get_view()[:9]).reshape(3, 3)
            # PyMOL view matrix rows/cols: columns of R^T map world -> camera (x=right, y=up, z=towards viewer)
            d_cam = Rv.T @ v_disp
            o_cam = Rv.T @ v_out
            in_plane = np.hypot(d_cam[0], d_cam[1])
            # Prefer moved body in front (z >= 0) or at periphery (large |x|, |y|)
            proj = xyz_all @ Rv
            span_x = np.ptp(proj[:, 0])
            span_y = np.ptp(proj[:, 1])
            aspect_bonus = (span_x / max(span_y, 1.0)) if prefer_wide else 0.0
            front_bonus = 0.35 * max(o_cam[2], -0.2) + 0.25 * np.hypot(o_cam[0], o_cam[1])
            score = 2.0 * in_plane + front_bonus + 0.35 * min(aspect_bonus, 1.8)
            if best is None or score > best[0]:
                best = (score, ay, ax_, in_plane, o_cam[2])
    _, ay, ax_, in_plane, oz = best
    cmd.set_view(base)
    cmd.turn("y", ay)
    cmd.turn("x", ax_)
    print(f"  optimal hinge view: turn y={ay} x={ax_} (in_plane={in_plane:.2f}, front_z={oz:.2f})", flush=True)


def render_rnf213():
    print("Rendering RNF213 (4,534 x 4,529 aa)...", flush=True)
    d, moved_pdb = load_icarus_meta("rnf213")
    cmd.reinitialize()
    setup_style()
    cmd.load(str(STRUCTS / "9G09_A.pdb"), "tgt")
    cmd.load(str(moved_pdb), "icarus")
    cmd.remove("hydro or solvent")
    cmd.hide("everything")
    cmd.show("cartoon")
    # Slightly thicker cartoon for 4,534-aa clarity at figure scale
    cmd.set("cartoon_oval_length", 1.85)
    cmd.set("cartoon_oval_width", 0.55)
    cmd.set("cartoon_loop_radius", 0.55)

    set_col("c_tgt", GREY)
    set_col("c_aln", COBALT)
    set_col("c_far", [0.89, 0.55, 0.36])  # subtle warm accent for distant loops > 5A
    cmd.color("c_tgt", "tgt")
    cmd.set("cartoon_transparency", 0.45, "tgt")
    cmd.color("c_far", "icarus")
    cmd.set("cartoon_transparency", 0.25, "icarus")

    # Color aligned residues <= 5A vivid cobalt using pairs.tsv
    pt = next((RUNS / "rnf213" / "icarus2" / "full_out").glob("*.pairs.tsv"))
    close_res = []
    with open(pt) as f:
        hdr = f.readline().strip().split("\t")
        for line in f:
            r = dict(zip(hdr, line.strip().split("\t")))
            if r["resid1"] != "-" and r["dist"] != "-" and float(r["dist"]) <= 5.0:
                close_res.append(r["resid1"])
    for k in range(0, len(close_res), 150):
        sel = "icarus and resi " + "+".join(close_res[k:k + 150])
        cmd.color("c_aln", sel)
        cmd.set("cartoon_transparency", 0.0, sel)

    cmd.orient("tgt")
    # Make widest landscape orientation
    xyz = np.array([a.coord for a in cmd.get_model("tgt and name CA").atom])
    xyz -= xyz.mean(0)
    base = cmd.get_view()
    best = None
    for az in range(-90, 91, 15):
        for ay in (-30, 0, 30):
            cmd.set_view(base)
            cmd.turn("y", ay)
            cmd.turn("z", az)
            Rv = np.array(cmd.get_view()[:9]).reshape(3, 3)
            p = xyz @ Rv
            ratio = np.ptp(p[:, 0]) / max(np.ptp(p[:, 1]), 1.0)
            # Prefer ~1.5-1.8 aspect ratio
            score = -abs(ratio - 1.65) - 0.15 * np.ptp(p[:, 2]) / max(np.ptp(p[:, 0]), 1.0)
            if best is None or score > best[0]:
                best = (score, ay, az, ratio)
    cmd.set_view(base)
    cmd.turn("y", best[1])
    cmd.turn("z", best[2])
    cmd.zoom("tgt or icarus", 2.0)
    cmd.ray(2000, 1250)
    cmd.png(str(OUT / "rnf213_icarus.png"), dpi=300)
    print(f"  saved rnf213_icarus.png (aspect={best[3]:.2f})", flush=True)


def render_multibody_pair(pair_id, q_file, t_file, body_specs, moved_body_resi, size=(1500, 1250)):
    """Render matched rigid vs ICARUS2 multi-body views in the exact same camera frame.
    body_specs: list of (resi_range_str, color_rgb, is_moved_body)
    """
    print(f"Rendering {pair_id}...", flush=True)
    d, moved_pdb = load_icarus_meta(pair_id)
    peeled = d["peeled"]  # 1 or 2
    peeled_file = q_file if peeled == 1 else t_file
    fixed_file = t_file if peeled == 1 else q_file

    cmd.reinitialize()
    setup_style()
    cmd.load(str(STRUCTS / fixed_file), "tgt")
    cmd.load(str(STRUCTS / peeled_file), "rigid")
    cmd.load(str(moved_pdb), "icarus")
    apply_transform("rigid", d["rigid_transform"])
    cmd.remove("hydro or solvent")
    cmd.hide("everything")
    cmd.show("cartoon")
    cmd.set("cartoon_oval_length", 1.70)
    cmd.set("cartoon_oval_width", 0.50)
    cmd.set("cartoon_loop_radius", 0.50)

    set_col("c_tgt", GREY)
    set_col("c_miss", ROSE_MISS)
    cmd.color("c_tgt", "tgt")
    cmd.set("cartoon_transparency", 0.44, "tgt")

    # Color bodies consistently between rigid and icarus
    for idx, (rng, rgb, is_moved) in enumerate(body_specs):
        cn = set_col(f"c_b{idx}", rgb)
        cmd.color(cn, f"icarus and resi {rng}")
        cmd.set("cartoon_transparency", 0.0, f"icarus and resi {rng}")
        if is_moved:
            # In rigid view: show the displaced body in distinct translucent rose-orange so the mismatch pops!
            cmd.color("c_miss", f"rigid and resi {rng}")
            cmd.set("cartoon_transparency", 0.18, f"rigid and resi {rng}")
        else:
            cmd.color(cn, f"rigid and resi {rng}")
            cmd.set("cartoon_transparency", 0.0, f"rigid and resi {rng}")

    orient_hinge_view("tgt", "rigid", "icarus", moved_body_resi)
    cmd.zoom("tgt or rigid or icarus", 12.0, complete=1)

    W, H = size
    # Rigid render
    cmd.disable("icarus")
    cmd.enable("rigid")
    cmd.ray(W, H)
    cmd.png(str(OUT / f"{pair_id}_rigid.png"), dpi=300)

    # ICARUS2 render
    cmd.disable("rigid")
    cmd.enable("icarus")
    cmd.ray(W, H)
    cmd.png(str(OUT / f"{pair_id}_icarus.png"), dpi=300)
    print(f"  saved {pair_id}_rigid.png and {pair_id}_icarus.png", flush=True)


ONLY = os.environ.get("ONLY_PAIR", "")

# 1. RNF213 (4,534 x 4,529 aa)
if not ONLY or ONLY == "rnf213":
    render_rnf213()

# 2. DNA-PKcs vs ATM (3,802 x 2,791 aa): B1 (7-1165, teal), B2 (1166-1982, orange, moved 90 A!), B3 (1983-4128, cobalt)
if not ONLY or ONLY == "dnapkcs_atm":
    render_multibody_pair(
        "dnapkcs_atm", "7SU3_A.pdb", "7NI5_A.pdb",
        body_specs=[
            ("7-1165", TEAL, False),
            ("1166-1982", ORANGE, True),
            ("1983-4128", COBALT, False),
        ],
        moved_body_resi="1166-1982",
        size=(1450, 1250),
    )

# 3. PRP8 Human vs Yeast (2,250 x 1,922 aa): peeled=2 (5LJ3_A): B1 (128-1827, cobalt), B2 (1837-2085, orange, 76 deg!)
if not ONLY or ONLY == "prp8":
    render_multibody_pair(
        "prp8", "6QDV_A.pdb", "5LJ3_A.pdb",
        body_specs=[
            ("128-1827", COBALT, False),
            ("1837-2085", ORANGE, True),
        ],
        moved_body_resi="1837-2085",
        size=(1450, 1250),
    )

# 4. Piezo2 vs Piezo1 (1,817 x 1,498 aa): peeled=1 (6KG7_A): B1 (8-2471, cobalt blade), B2 (2472-2822, orange pore+cap, 33 deg!)
if not ONLY or ONLY == "piezo":
    render_multibody_pair(
        "piezo", "6KG7_A.pdb", "7WLU_A.pdb",
        body_specs=[
            ("8-2471", COBALT, False),
            ("2472-2822", ORANGE, True),
        ],
        moved_body_resi="2472-2822",
        size=(1450, 1250),
    )
print("ALL PYMOL RENDERS COMPLETE!", flush=True)
