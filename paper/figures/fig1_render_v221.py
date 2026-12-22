"""PyMOL renders for Figure 1 (v2.21.0): ABL1 SH3-SH2 onto CRKL SH2-SH3.

Run inside PyMOL 3.0.3:
    pymol -cq fig1_render_v221.py
Writes paper/figures/fig1_build/a_rigid.png, a_icarus.png, and a_markers.tsv.
"""
import json
import os

import numpy as np
from pymol import cmd

HERE = os.environ.get("FIG_SRC_DIR", os.getcwd())
OUT_BASE = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.environ.get("ICARUS_BENCHMARK_ROOT", os.path.join(HERE, "..", "..")))
BUILD = os.path.join(HERE, "fig1_build")
os.makedirs(BUILD, exist_ok=True)

# Harmonized Nature Biotechnology palette
COBALT = [0.114, 0.373, 0.722]      # #1D5FB8  (ICARUS2 signature cobalt / SH3)
COBALT_L = [0.435, 0.659, 0.910]    # #6FA8E8
COBALT_D = [0.075, 0.247, 0.482]    # #133F7B
ORANGE = [0.910, 0.376, 0.173]      # #E8602C  (SH2 / LID / rival accent)
ORANGE_L = [0.961, 0.659, 0.518]    # #F5A884
ORANGE_D = [0.690, 0.263, 0.106]    # #B0431B
GREY = [0.812, 0.804, 0.788]        # #CFCDC9  (fixed reference structure)
GHOST_UNALN = [0.847, 0.745, 0.745] # #D8BEBE  (unaligned / >5 A ghost)


def style():
    """Crisp Nature-style flat outlined cartoon lighting."""
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_highlight_color", -1)
    cmd.set("cartoon_loop_radius", 0.40)
    cmd.set("cartoon_oval_length", 1.45)
    cmd.set("cartoon_oval_width", 0.42)
    cmd.set("cartoon_rect_length", 1.55)
    cmd.set("cartoon_rect_width", 0.42)
    cmd.set("cartoon_dumbbell_length", 1.60)
    cmd.set("cartoon_dumbbell_width", 0.32)
    cmd.set("cartoon_dumbbell_radius", 0.24)
    cmd.set("cartoon_discrete_colors", 1)
    cmd.set("ray_trace_mode", 1)
    cmd.set("ray_trace_color", "0x555450")
    cmd.set("ray_trace_gain", 0.04)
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


def color(name, rgb):
    cmd.set_color(name, rgb)
    return name


def centroid_ca(path, chain, a, b):
    xyz = []
    for line in open(path):
        if line.startswith("ATOM") and line[12:16].strip() == "CA" and (chain is None or line[21] == chain):
            r = int(line[22:26])
            if a <= r <= b:
                xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.array(xyz).mean(axis=0)


def _read_png_alpha(path):
    """Pure-stdlib RGBA PNG reader returning (H, W) uint8 alpha array (handles filter types 0-4)."""
    import struct, zlib
    data = open(path, "rb").read()
    pos, idat = 8, []
    w = h = 0
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            w, h, bit_depth, color_type = struct.unpack(">IIBB", chunk[:10])
            assert bit_depth == 8 and color_type == 6, (bit_depth, color_type)
        elif ctype == b"IDAT":
            idat.append(chunk)
    raw = zlib.decompress(b"".join(idat))
    stride = w * 4
    out = np.zeros((h, stride), dtype=np.uint8)
    bpp = 4
    for y in range(h):
        flt = raw[y * (stride + 1)]
        row = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=y * (stride + 1) + 1).astype(np.int32)
        prev = out[y - 1].astype(np.int32) if y > 0 else np.zeros(stride, dtype=np.int32)
        if flt == 0:
            recon = row
        elif flt == 1:
            recon = row.copy()
            for i in range(bpp, stride):
                recon[i] = (recon[i] + recon[i - bpp]) & 255
        elif flt == 2:
            recon = (row + prev) & 255
        elif flt == 3:
            recon = row.copy()
            for i in range(stride):
                a = recon[i - bpp] if i >= bpp else 0
                recon[i] = (recon[i] + ((a + prev[i]) >> 1)) & 255
        elif flt == 4:
            recon = row.copy()
            for i in range(stride):
                a = int(recon[i - bpp]) if i >= bpp else 0
                b = int(prev[i])
                c = int(prev[i - bpp]) if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                recon[i] = (recon[i] + pr) & 255
        else:
            raise ValueError("Unsupported PNG filter %d" % flt)
        out[y] = recon.astype(np.uint8)
    return out.reshape(h, w, 4)[:, :, 3]


def marker_pixels(points, width, height, path_png):
    """Pixel position of each 3D point in the current view."""
    out = []
    enabled = cmd.get_names("objects", enabled_only=1)
    for o in enabled:
        cmd.disable(o)
    for i, p in enumerate(points):
        nm = "mk%d" % i
        cmd.pseudoatom(nm, pos=list(map(float, p)))
        cmd.hide("everything", nm)
        cmd.show("spheres", nm)
        cmd.set("sphere_scale", 0.8, nm)
        cmd.color("red", nm)
        cmd.set("ray_trace_mode", 0)
        cmd.ray(width, height)
        cmd.png(path_png, dpi=600)
        alpha = _read_png_alpha(path_png)
        ys, xs = np.where(alpha > 128)
        out.append((xs.mean(), ys.mean(), alpha.shape[1], alpha.shape[0]))
        cmd.delete(nm)
    cmd.set("ray_trace_mode", 1)
    for o in enabled:
        cmd.enable(o)
    os.remove(path_png)
    return out


def render_fig1():
    EX = os.path.join(ROOT, "data", "report_2026-10", "examples", "ex3_sh3_sh2_order")
    V221 = os.path.join(ROOT, "data", "v221_rerun", "examples", "paper", "ex3_sh3_sh2_order", "runs", "icarus")
    sup = os.path.join(V221, "bcsh004a_vs_bcsh004b.superposed.pdb")
    aln = json.load(open(os.path.join(V221, "bcsh004a_vs_bcsh004b.json")))
    assert aln["icarus_version"] == "2.21.0"
    (sa0, sa1, sc0, sc1), (ta0, ta1, tc0, tc1) = [
        (int(b["start"]["resid"]), int(b["end"]["resid"]),
         int(b["target"]["start"]["resid"]), int(b["target"]["end"]["resid"]))
        for b in aln["bodies"]
    ]
    cmd.reinitialize()
    style()
    cmd.load(os.path.join(EX, "inputs", "bcsh004b.pdb"), "crkl")
    cmd.load(os.path.join(EX, "runs", "tmalign", "moved.pdb"), "abl_rigid")
    cmd.load(sup, "sup")
    cmd.create("abl_icarus", "sup and chain A")
    cmd.delete("sup")
    cmd.remove("hydro")
    cmd.hide("everything")
    cmd.show("cartoon")
    color("c_sh3", COBALT)
    color("c_sh2", ORANGE)
    color("c_tgt", GREY)
    cmd.color("c_tgt", "crkl")
    cmd.color("c_sh3", "(abl_rigid or abl_icarus) and resi %d-%d" % (sa0, sa1))
    cmd.color("c_sh2", "(abl_rigid or abl_icarus) and resi %d-%d" % (ta0, ta1))
    cmd.orient("crkl or abl_rigid")
    cmd.turn("y", -10)
    cmd.turn("z", 8)
    cmd.zoom("crkl or abl_rigid or abl_icarus", 1.5)
    W, H = 2400, 1900
    p_rigid = centroid_ca(os.path.join(EX, "runs", "tmalign", "moved.pdb"), None, sa0, sa1)
    p_crkl = centroid_ca(os.path.join(EX, "inputs", "bcsh004b.pdb"), None, sc0, sc1)
    p_icar = centroid_ca(sup, "A", sa0, sa1)
    cmd.disable("abl_icarus")
    mk = marker_pixels([p_rigid, p_crkl, p_icar], W, H, os.path.join(BUILD, "_marker.png"))
    with open(os.path.join(BUILD, "a_markers.tsv"), "w") as f:
        f.write("point\tx_px\ty_px\twidth_px\theight_px\n")
        for nm, (x, y, w, h) in zip(["sh3_rigid", "sh3_crkl", "sh3_icarus"], mk):
            f.write("%s\t%.2f\t%.2f\t%d\t%d\n" % (nm, x, y, w, h))
    cmd.ray(W, H)
    cmd.png(os.path.join(BUILD, "a_rigid.png"), dpi=600)
    cmd.disable("abl_rigid")
    cmd.enable("abl_icarus")
    cmd.ray(W, H)
    cmd.png(os.path.join(BUILD, "a_icarus.png"), dpi=600)
    print("Rendered Fig 1a v2.21.0 successfully:", BUILD)


if os.environ.get("FIG_RENDER_LIB") != "1":
    render_fig1()
