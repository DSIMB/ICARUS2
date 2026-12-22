"""PyMOL renders for Figure 2c (v2.21.0): ConA vs Pea Lectin (circular permutation) and AdK (hinge motion).

Run inside PyMOL 3.0.3:
    FIG_SRC_DIR=... pymol -cq fig2_render_v221.py
Writes paper/figures/fig2_build/{lectin_cp,adk_hinge}_{rigid,icarus}.png and adk_hinge_markers.tsv.
"""
import glob
import os
import re

import numpy as np
from pymol import cmd

os.environ["FIG_RENDER_LIB"] = "1"
HERE = os.environ.get("FIG_SRC_DIR", os.getcwd())
exec(open(os.path.join(HERE, "fig1_render_v221.py")).read())  # style(), color(), palette, marker_pixels
HERE = os.environ.get("FIG_SRC_DIR", os.getcwd())
OUT2 = os.path.join(HERE, "fig2_build")
os.makedirs(OUT2, exist_ok=True)
OLD_PAIRS = os.environ.get("ICARUS_FIG2_PAIRS", os.path.join(ROOT, "data", "examples", "fig2_pairs"))
P21 = os.path.join(ROOT, "data", "paper_2100", "examples")
R26 = os.path.join(ROOT, "data", "report_2026-10", "examples")


def tmalign_matrix(path):
    rows = []
    for line in open(path):
        f = line.split()
        if len(f) == 5 and f[0] in "012":
            rows.append([float(v) for v in f[1:]])
    m = np.array(rows)
    return m[:, 0], m[:, 1:]  # X = t + U x moves structure 1 onto structure 2


def bodies_of(sup):
    out = []
    for line in open(sup):
        m = re.match(r"REMARK body (B\d+) \S+ (-?\d+)\S*-(-?\d+)\S* ->", line)
        if m:
            out.append((m.group(1), int(m.group(2)), int(m.group(3))))
    return out


def ca_centroid(obj, r0, r1):
    m = cmd.get_model("%s and name CA and resi %d-%d" % (obj, r0, r1))
    return np.array([a.coord for a in m.atom]).mean(axis=0)


def best_two_body_view(obj, b1_range, b2_range):
    """Orient so B1 (N-half) and B2 (C-half) separate clearly left-to-right on screen."""
    c1 = ca_centroid(obj, *b1_range)
    c2 = ca_centroid(obj, *b2_range)
    vec = c2 - c1
    vec = vec / np.linalg.norm(vec)
    xyz = np.array([a.coord for a in cmd.get_model("%s and name CA" % obj).atom])
    e1 = np.linalg.svd(xyz - xyz.mean(axis=0))[2][0]
    base = cmd.get_view()
    R0 = np.array(base[:9]).reshape(3, 3)
    use_T = abs((R0.T @ e1)[0]) > abs((R0 @ e1)[0])
    best = None
    for ay in range(-180, 180, 15):
        for ax_ in range(-75, 76, 15):
            cmd.set_view(base)
            cmd.turn("y", ay)
            cmd.turn("x", ax_)
            Rv = np.array(cmd.get_view()[:9]).reshape(3, 3)
            c = (Rv.T @ vec) if use_T else (Rv @ vec)
            # Maximize horizontal separation (c[0] > 0 means B1 left, B2 right) and keep molecule flat/wide
            proj_x = c[0]
            score = proj_x - 0.35 * abs(c[1]) - 0.4 * abs(c[2])
            if best is None or score > best[0]:
                best = (score, ay, ax_, c)
    _, ay, ax_, c = best
    cmd.set_view(base)
    cmd.turn("y", ay)
    cmd.turn("x", ax_)
    print("lectin optimal view: turn y %d x %d, vec_cam=(%.2f, %.2f, %.2f)" % (ay, ax_, c[0], c[1], c[2]))


def hinge_view(sup):
    """View placing LID displacement cleanly in the image plane."""
    best = None
    for b, r0, r1 in bodies_of(sup):
        c_fix = ca_centroid("tgt", r0, r1)
        d_rig = np.linalg.norm(ca_centroid("rigid", r0, r1) - c_fix)
        d_ica = np.linalg.norm(ca_centroid("icarus", r0, r1) - c_fix)
        if best is None or d_rig > best[4][0]:
            best = (b, r0, r1, [ca_centroid("rigid", r0, r1), c_fix, ca_centroid("icarus", r0, r1)], (d_rig, d_ica))
    b, r0, r1, pts, dists = best
    vec = pts[0] - pts[1]
    xyz = np.array([a.coord for a in cmd.get_model("tgt and name CA").atom])
    e1 = np.linalg.svd(xyz - xyz.mean(axis=0))[2][0]
    base = cmd.get_view()
    R0 = np.array(base[:9]).reshape(3, 3)
    use_T = abs((R0.T @ e1)[0]) > abs((R0 @ e1)[0])
    scores = []
    for ay in range(-80, 81, 20):
        for ax_ in range(-80, 81, 20):
            cmd.set_view(base)
            cmd.turn("y", ay)
            cmd.turn("x", ax_)
            Rv = np.array(cmd.get_view()[:9]).reshape(3, 3)
            c = (Rv.T @ vec) if use_T else (Rv @ vec)
            scores.append((-np.hypot(c[0], c[1]) / np.linalg.norm(vec), abs(ay) + abs(ax_), ay, ax_))
    scores.sort()
    _, _, ay, ax_ = scores[0]
    cmd.set_view(base)
    cmd.turn("y", ay)
    cmd.turn("x", ax_)
    print("hinge view: body %s %d-%d, rigid %.2f A, icarus %.2f A, turn y %d x %d" % (
        b, r0, r1, dists[0], dists[1], ay, ax_))
    return best


def render_lectin():
    name, ex, s1, s2 = "lectin_cp", "ex1_lectin_cp", "d1nls__", "d2bqpa_"
    sup = glob.glob(os.path.join(P21, name, "runs", "icarus", "*.superposed.pdb"))[0]
    t, U = tmalign_matrix(os.path.join(R26, ex, "runs", "tmalign", "matrix.txt"))
    cmd.reinitialize()
    style()
    cmd.load(os.path.join(P21, name, "inputs", s1 + ".pdb"), "tgt")
    cmd.load(os.path.join(P21, name, "inputs", s2 + ".pdb"), "rigid")
    cmd.load(os.path.join(P21, name, "runs", "icarus", "moved.pdb"), "icarus")
    Ui, ti = U.T, -U.T @ t
    cmd.alter_state(1, "rigid", "(x,y,z)=(%r*x+%r*y+%r*z+%r, %r*x+%r*y+%r*z+%r, %r*x+%r*y+%r*z+%r)" % (
        Ui[0, 0], Ui[0, 1], Ui[0, 2], ti[0], Ui[1, 0], Ui[1, 1], Ui[1, 2], ti[1], Ui[2, 0], Ui[2, 1], Ui[2, 2], ti[2]))
    cmd.remove("hydro or solvent or hetatm")
    cmd.hide("everything")
    cmd.show("cartoon")
    cmd.set("cartoon_gap_cutoff", 0)

    # Make fixed ConA slightly softer/translucent grey so aligned/unaligned Pea Lectin halves pop out sharply
    color("c_fixed", [0.80, 0.80, 0.79])
    color("c_b1", COBALT)       # Pea Lectin N-half (1-103)
    color("c_b2", ORANGE)       # Pea Lectin C-half (104-234)
    color("c_unaligned", [0.85, 0.84, 0.86])  # unaligned in TM-align
    cmd.color("c_fixed", "tgt")
    cmd.set("cartoon_transparency", 0.42, "tgt")

    # Pairs within 5 A
    paired = {}
    for obj, col in (("rigid", 1), ("icarus", 0)):
        rows = [l.split("\t") for l in open(os.path.join(OLD_PAIRS, "%s_%s.tsv" % (name, obj))).read().split("\n")[1:]]
        paired[obj] = {int(r[col]) for r in rows if len(r) == 3 and float(r[2]) <= 5.0}

    # Color rigid: aligned C-half (orange) vivid opaque; unaligned N-half faded translucent ghost!
    cmd.color("c_unaligned", "rigid")
    cmd.set("cartoon_transparency", 0.72, "rigid")
    # Also color icarus: unaligned residues faint, aligned B1 vivid cobalt, aligned B2 vivid orange
    cmd.color("c_unaligned", "icarus")
    cmd.set("cartoon_transparency", 0.65, "icarus")

    bods = bodies_of(sup)  # B1: 1-103, B2: 104-234
    for i, (b, r0, r1) in enumerate(bods):
        cn = "c_b1" if i == 0 else "c_b2"
        for obj in ("rigid", "icarus"):
            ids = sorted(r for r in paired[obj] if r0 <= r <= r1)
            for k in range(0, len(ids), 60):
                sel = "%s and resi %s" % (obj, "+".join(str(r) for r in ids[k:k + 60]))
                cmd.color(cn, sel)
                cmd.set("cartoon_transparency", 0.0, sel)

    # Also highlight the unaligned N-half of rigid (1-103) in subtle pale dashed/red-tinted translucent ribbon
    # so viewer clearly sees "the entire left/N-terminal half is present in 3D, yet dropped by sequential TM-align!"
    color("c_dropped", [0.86, 0.62, 0.62])
    cmd.color("c_dropped", "rigid and resi 1-103")
    cmd.set("cartoon_transparency", 0.48, "rigid and resi 1-103")

    cmd.orient("tgt")
    best_two_body_view("icarus", (1, 103), (104, 234))
    cmd.turn("z", -70)  # rotate to wide landscape orientation with B1 (blue) on left, B2 (orange) on right
    cmd.zoom("tgt or rigid or icarus", 1.0)
    for obj in ("rigid", "icarus"):
        cmd.disable("rigid")
        cmd.disable("icarus")
        cmd.enable(obj)
        cmd.ray(1800, 1450)
        cmd.png(os.path.join(OUT2, "%s_%s.png" % (name, obj)), dpi=600)
    print("Rendered lectin_cp successfully")


def render_adk():
    name, ex, s1, s2 = "adk_hinge", "ex4b_adk_hinge", "AdK_4AKE_A", "AdK_1AKE_A"
    sup = glob.glob(os.path.join(P21, name, "runs", "icarus", "*.superposed.pdb"))[0]
    t, U = tmalign_matrix(os.path.join(R26, ex, "runs", "tmalign", "matrix.txt"))
    cmd.reinitialize()
    style()
    cmd.load(os.path.join(P21, name, "inputs", s1 + ".pdb"), "tgt")
    cmd.load(os.path.join(P21, name, "inputs", s2 + ".pdb"), "rigid")
    cmd.load(os.path.join(P21, name, "runs", "icarus", "moved.pdb"), "icarus")
    Ui, ti = U.T, -U.T @ t
    cmd.alter_state(1, "rigid", "(x,y,z)=(%r*x+%r*y+%r*z+%r, %r*x+%r*y+%r*z+%r, %r*x+%r*y+%r*z+%r)" % (
        Ui[0, 0], Ui[0, 1], Ui[0, 2], ti[0], Ui[1, 0], Ui[1, 1], Ui[1, 2], ti[1], Ui[2, 0], Ui[2, 1], Ui[2, 2], ti[2]))
    cmd.remove("hydro or solvent or hetatm")
    cmd.hide("everything")
    cmd.show("cartoon")
    cmd.set("cartoon_gap_cutoff", 0)
    color("c_fixed", GREY)
    color("c_ghost", [0.90, 0.78, 0.78])  # subtle pale rose-grey for residues > 5 A away
    cmd.color("c_fixed", "tgt")
    cmd.set("cartoon_transparency", 0.35, "tgt")
    cmd.color("c_ghost", "rigid or icarus")
    cmd.set("cartoon_transparency", 0.30, "rigid")

    paired = {}
    for obj, col in (("rigid", 1), ("icarus", 0)):
        rows = [l.split("\t") for l in open(os.path.join(OLD_PAIRS, "%s_%s.tsv" % (name, obj))).read().split("\n")[1:]]
        paired[obj] = {int(r[col]) for r in rows if len(r) == 3 and float(r[2]) <= 5.0}

    pal = [COBALT, ORANGE_L, COBALT_L, ORANGE, COBALT_D]  # B4 (LID 117-164) in vivid orange
    for i, (b, r0, r1) in enumerate(bodies_of(sup)):
        cn = color("c_body%d" % i, pal[i % len(pal)])
        for obj in ("rigid", "icarus"):
            ids = sorted(r for r in paired[obj] if r0 <= r <= r1)
            for k in range(0, len(ids), 60):
                sel = "%s and resi %s" % (obj, "+".join(str(r) for r in ids[k:k + 60]))
                cmd.color(cn, sel)
                cmd.set("cartoon_transparency", 0.0, sel)

    cmd.orient("tgt")
    hinge = hinge_view(sup)
    cmd.zoom("tgt or rigid or icarus", 1.0)
    b, r0, r1, pts, dists = hinge
    mk = marker_pixels(pts, 1800, 1450, os.path.join(OUT2, "_marker.png"))
    with open(os.path.join(OUT2, "%s_markers.tsv" % name), "w") as f:
        f.write("point\tx_px\ty_px\twidth_px\theight_px\tbody\tresidues\tdistance_to_fixed_A\n")
        for nm, (x, y, w, h), dd in zip(["rigid", "fixed", "icarus"], mk, [dists[0], 0.0, dists[1]]):
            f.write("%s\t%.2f\t%.2f\t%d\t%d\t%s\t%d-%d\t%.4f\n" % (nm, x, y, w, h, b, r0, r1, dd))
    for obj in ("rigid", "icarus"):
        cmd.disable("rigid")
        cmd.disable("icarus")
        cmd.enable(obj)
        cmd.ray(1800, 1450)
        cmd.png(os.path.join(OUT2, "%s_%s.png" % (name, obj)), dpi=600)
    print("Rendered adk_hinge successfully")


render_lectin()
render_adk()
