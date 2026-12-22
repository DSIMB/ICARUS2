#!/usr/bin/env python3
"""Head-to-head single-core benchmark of ICARUS2 vs 12 competitor methods
on 5 iconic exceptionally large single-chain protein pairs (1,498 to 4,534 aa).

Measures exact 1-core CPU time (user+sys), wall time, peak RSS (MB) via /usr/bin/time -v,
unified TM-score via `icarus score`, native scores, and verbatim failure modes.
"""
import concurrent.futures
import csv
import difflib
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("ICARUS_BENCHMARK_ROOT", Path(__file__).resolve().parents[3]))
BASE = Path(os.environ.get("ICARUS_BIG_PROTEINS_DIR", ROOT / "research" / "big_proteins"))
STRUCTS = BASE / "structures"
RUNS = BASE / "runs"
RUNS.mkdir(parents=True, exist_ok=True)

ICARUS = os.environ.get("ICARUS_BIN", shutil.which("icarus") or "icarus")
TMALIGN = os.environ.get("TMALIGN_BIN", shutil.which("TMalign") or str(ROOT / "data/tools/TMalign"))
USALIGN = os.environ.get("USALIGN_BIN", shutil.which("USalign") or str(ROOT / "data/tools/USalign"))
FOLDSEEK = os.environ.get("FOLDSEEK_BIN", shutil.which("foldseek") or str(ROOT / "data/tools/foldseek"))
KPAX = os.environ.get("KPAX_BIN", shutil.which("kpax") or str(ROOT / "data/tools/kpax"))
RESEEK = os.environ.get("RESEEK_BIN", shutil.which("reseek") or str(ROOT / "data/tools/reseek"))
DALI_HOME = Path(os.environ.get("DALI_HOME", str(ROOT / "data/tools/DaliLite.v5")))
FATCAT_DIR = Path(os.environ.get("FATCAT_DIR", str(ROOT / "data/tools/fatcat2")))
FATCAT_BIN = os.environ.get("FATCAT_BIN", shutil.which("FATCAT") or str(FATCAT_DIR / "FATCATMain" / "FATCAT"))

KPAX_OPTS = [
    "-nosubdirs", "-nohex", "-novmd", "-nojmol", "-nomatrix", "-nosse",
    "-nofasta", "-nopir", "-nokrmsd", "-noprofit", "-notops", "-norank",
    "-norainbow", "-pdb",
]
FOLDSEEK_COLS = (
    "query,target,u,t,alntmscore,qtmscore,ttmscore,alnlen,rmsd,lddt,fident,evalue,bits,prob,"
    "qstart,qend,tstart,tend,qlen,tlen"
)

TIMEOUT_S = 600  # 10 minutes per pair x method

PAIRS = [
    dict(
        pair_id="rnf213",
        label="RNF213 (Mouse vs Human)",
        q="9T8H_B", t="9G09_A",
        bio="Largest single-chain E3 ubiquitin ligase & dynein-like AAA+ ring (Moyamoya / immunity)",
    ),
    dict(
        pair_id="dnapkcs_atm",
        label="DNA-PKcs vs ATM (Human PIKKs)",
        q="7SU3_A", t="7NI5_A",
        bio="Remote DDR PIKK kinases (14.7% seq id) with massive HEAT-cradle remodeling",
    ),
    dict(
        pair_id="dynein",
        label="Dynein-2 vs Dynein-1 (Human vs Dicty.)",
        q="4RH7_A", t="3VKG_A",
        bio="Cross-species AAA+ motor domain (pre- vs post-powerstroke, 77 A linker swing)",
    ),
    dict(
        pair_id="prp8",
        label="PRP8 Spliceosome (Human vs Yeast)",
        q="6QDV_A", t="5LJ3_A",
        bio="Cross-kingdom spliceosomal core scaffold (C-terminal RNaseH/Jab1 domain swing)",
    ),
    dict(
        pair_id="piezo",
        label="Piezo2 vs Piezo1 (Curved vs Flattened)",
        q="6KG7_A", t="7WLU_A",
        bio="Mechanosensitive ion channel paralogs (propeller blade flattening transition)",
    ),
]

THREE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M",
}


def count_ca(pdb_path):
    n = 0
    for line in open(pdb_path):
        if line.startswith("ATOM") and line[12:16] == " CA ":
            n += 1
    return n


def parse_gnu_time(path):
    """Parse /usr/bin/time -v output -> (cpu_s, wall_s, peak_ram_mb)."""
    if not os.path.exists(path):
        return None, None, None
    txt = open(path, errors="replace").read()
    user = sys_t = wall = rss_kb = None
    m = re.search(r"User time \(seconds\):\s*([\d.]+)", txt)
    if m:
        user = float(m.group(1))
    m = re.search(r"System time \(seconds\):\s*([\d.]+)", txt)
    if m:
        sys_t = float(m.group(1))
    m = re.search(r"Elapsed \(wall clock\) time \([^)]+\):\s*(\S+)", txt)
    if m:
        parts = m.group(1).split(":")
        if len(parts) == 3:
            wall = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        elif len(parts) == 2:
            wall = int(parts[0]) * 60 + float(parts[1])
        else:
            wall = float(parts[0])
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", txt)
    if m:
        rss_kb = int(m.group(1))
    cpu = (user + sys_t) if (user is not None and sys_t is not None) else None
    ram = (rss_kb / 1024.0) if rss_kb is not None else None
    return cpu, wall, ram


def run_timed(cmd, wd, name, core=2, timeout=TIMEOUT_S, cwd=None, env=None):
    """Run command pinned to a dedicated physical core with /usr/bin/time -v and process-group kill on timeout."""
    tfile = Path(wd) / f"{name}.time"
    if tfile.exists():
        tfile.unlink()
    full_env = os.environ.copy()
    full_env["OMP_NUM_THREADS"] = "1"
    full_env["OPENBLAS_NUM_THREADS"] = "1"
    full_env["MKL_NUM_THREADS"] = "1"
    full_env["LC_ALL"] = "C"
    if env:
        full_env.update(env)
    wrapped = ["/usr/bin/time", "-v", "-o", str(tfile), "taskset", "-c", str(core)] + [str(c) for c in cmd]
    t0 = time.perf_counter()
    timed_out = False
    proc = subprocess.Popen(
        wrapped,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
        env=full_env,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            out, err = proc.communicate(timeout=5)
        except Exception:
            out, err = "", ""
        rc = -9
    wall_py = time.perf_counter() - t0
    (Path(wd) / f"{name}.out").write_text(out or "")
    (Path(wd) / f"{name}.err").write_text(err or "")
    cpu, wall, ram = parse_gnu_time(tfile)
    if wall is None:
        wall = wall_py
    if cpu is None and timed_out:
        cpu = wall
    return dict(rc=rc, out=out or "", err=err or "", timed_out=timed_out, cpu_s=cpu, wall_s=wall, ram_mb=ram)


def score_unified(moved_pdb, fixed_pdb, lnorm):
    """Compute unified TM-score, aligned, close(<=5A), rmsd_close via `icarus score`."""
    r = subprocess.run(
        [ICARUS, "score", str(moved_pdb), str(fixed_pdb), "--len", str(lnorm),
         "--columns", "tm,aligned,close,rmsd_close"],
        capture_output=True, text=True
    )
    if r.returncode != 0:
        return None
    lines = [l for l in r.stdout.strip().splitlines() if l and not l.startswith("#")]
    if not lines:
        return None
    f = lines[0].split("\t")
    if len(f) < 4:
        return None
    return dict(
        tm=float(f[0]),
        aligned=int(f[1]),
        close=int(f[2]),
        rmsd_close=None if f[3] == "NA" else float(f[3]),
    )


def apply_matrix_pdb(src, dst, rot, trans):
    with open(src) as f, open(dst, "w") as g:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                nx = trans[0] + rot[0][0] * x + rot[0][1] * y + rot[0][2] * z
                ny = trans[1] + rot[1][0] * x + rot[1][1] * y + rot[1][2] * z
                nz = trans[2] + rot[2][0] * x + rot[2][1] * y + rot[2][2] * z
                g.write(f"{line[:30]}{nx:8.3f}{ny:8.3f}{nz:8.3f}{line[54:]}")
        g.write("END\n")


def parse_tm_matrix(path):
    rot, trans = [], []
    lines = Path(path).read_text().splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith("m ") and "t[m]" in line:
            for k in range(3):
                f = lines[i + 1 + k].split()
                trans.append(float(f[1]))
                rot.append([float(f[2]), float(f[3]), float(f[4])])
            break
    return rot, trans


def parse_tm_stdout(text):
    out = {}
    m = re.search(r"Aligned length=\s*(\d+),\s*RMSD=\s*([\d.]+)", text)
    if m:
        out["aligned"] = int(m.group(1))
        out["rmsd"] = float(m.group(2))
    tms = re.findall(r"TM-score=\s*([\d.]+)\s*\([^=]*=\s*(\d+)", text)
    if tms:
        best = min(tms, key=lambda x: int(x[1]))
        out["tm_native"] = float(best[0])
    return out


def classify_failure(res, extra_text=""):
    txt = (res["out"] + "\n" + res["err"] + "\n" + extra_text).strip()
    if res["timed_out"]:
        return f"TIMEOUT (>{TIMEOUT_S}s)", f"Exceeded {TIMEOUT_S}s single-core timeout"
    if res["rc"] in (-11, 139):
        return "SEGFAULT", "Segmentation fault (SIGSEGV)"
    if res["rc"] in (-6, 134):
        return "ABORT", first_err_line(txt) or "SIGABRT"
    if "OutOfMemoryError" in txt or "out of memory" in txt.lower() or "bad_alloc" in txt:
        return "OOM", first_err_line(txt) or "Out of memory"
    if re.search(r"maximum|limit|too (many|large|long)|exceed|MAXRES|overflow", txt, re.I):
        return "RESIDUE_LIMIT", first_err_line(txt)
    return f"CRASH (rc={res['rc']})", first_err_line(txt) or f"Exit code {res['rc']}"


def first_err_line(txt):
    for line in txt.splitlines():
        s = line.strip()
        if not s:
            continue
        if any(k in s.lower() for k in ("error", "fatal", "exception", "limit", "max", "exceed", "segfault", "abort", "fail", "cannot", "too ")):
            return s[:160]
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    return lines[-1][:160] if lines else ""


def base_row(pair, lq, lt, method, kind):
    return dict(
        pair_id=pair["pair_id"], pair_label=pair["label"],
        query=pair["q"], target=pair["t"], L_q=lq, L_t=lt,
        method=method, kind=kind, status="OK", error_detail="",
        tm_unified="", tm_rigid="", tm_flex="", tm_native="",
        n_bodies="", n_aligned="", n_close_5a="", rmsd_core="",
        evalue="", prob="", cpu_s="", wall_s="", peak_ram_mb="",
    )


# ------------------------------------------------------------------ Method runners

def run_icarus2(pair, qpath, tpath, lq, lt, wd, core):
    row = base_row(pair, lq, lt, "ICARUS2", "flexible")
    lnorm = min(lq, lt)
    moved = wd / "moved.pdb"
    res = run_timed([ICARUS, "align", qpath, tpath, "--tsv", "--out-pdb", moved, "--force"], wd, "align", core=core)
    row["cpu_s"] = f"{res['cpu_s']:.3f}" if res["cpu_s"] is not None else ""
    row["wall_s"] = f"{res['wall_s']:.3f}" if res["wall_s"] is not None else ""
    row["peak_ram_mb"] = f"{res['ram_mb']:.1f}" if res["ram_mb"] is not None else ""
    lines = [l for l in res["out"].strip().splitlines() if l]
    if res["rc"] != 0 or len(lines) < 2:
        row["status"], row["error_detail"] = classify_failure(res)
        return row
    rec = dict(zip(lines[0].split("\t"), lines[1].split("\t")))
    fixed = qpath if rec["peeled"] == "2" else tpath
    sc = score_unified(moved, fixed, lnorm)
    row["tm_unified"] = f"{sc['tm']:.4f}" if sc else rec["tm_flex"]
    row["tm_rigid"] = f"{float(rec['tm_rigid']):.4f}"
    row["tm_flex"] = f"{float(rec['tm_flex']):.4f}"
    row["tm_native"] = f"{float(rec['tm_flex']):.4f}"
    row["n_bodies"] = rec["n_bodies"]
    row["n_aligned"] = rec["n_aligned"]
    row["n_close_5a"] = rec["n_core"]
    row["rmsd_core"] = rec["rmsd_core"]
    row["evalue"] = rec["evalue"]
    row["prob"] = rec["prob"]
    # Also generate full report, JSON, superposed PDB & pairs.tsv for PyMOL rendering
    full_dir = wd / "full_out"
    subprocess.run(
        [ICARUS, "align", str(qpath), str(tpath), "-o", str(full_dir),
         "--formats", "report,pdb,json,pairs,tsv", "--force", "-q"],
        capture_output=True, text=True,
    )
    return row


def run_tm_or_us(pair, qpath, tpath, lq, lt, wd, core, method, exe, extra=()):
    kind = "flexible" if "-mm" in extra and "7" in extra else "rigid"
    row = base_row(pair, lq, lt, method, kind)
    lnorm = min(lq, lt)
    mat = wd / "matrix.txt"
    if kind == "flexible":
        sup_prefix = wd / "sup"
        cmd = [exe, qpath, tpath, *extra, "-o", sup_prefix, "-m", mat]
    else:
        cmd = [exe, qpath, tpath, *extra, "-m", mat]
    res = run_timed(cmd, wd, "run", core=core)
    row["cpu_s"] = f"{res['cpu_s']:.3f}" if res["cpu_s"] is not None else ""
    row["wall_s"] = f"{res['wall_s']:.3f}" if res["wall_s"] is not None else ""
    row["peak_ram_mb"] = f"{res['ram_mb']:.1f}" if res["ram_mb"] is not None else ""
    if res["timed_out"] or res["rc"] != 0:
        row["status"], row["error_detail"] = classify_failure(res)
        return row
    own = parse_tm_stdout(res["out"])
    if kind == "flexible":
        moved = wd / "sup.pdb"
        if not moved.exists():
            # check sup_all_atm.pdb or similar
            cands = sorted(wd.glob("sup*.pdb"))
            moved = cands[0] if cands else moved
        if not moved.exists():
            row["status"], row["error_detail"] = "NO_OUTPUT", "US-align -mm 7 produced no superposed PDB"
            return row
        # US-align -mm 7 -o sup.pdb contains chain A (moved query) and chain B (target) or just moved query;
        # extract only first chain (moved query) cleanly so icarus score sees exact query!
        q_only = wd / "moved_q.pdb"
        first_ch = None
        with open(moved) as f, open(q_only, "w") as g:
            for line in f:
                if line.startswith("TER") and first_ch is not None:
                    break
                if line.startswith("ATOM"):
                    if first_ch is None:
                        first_ch = line[21]
                    if line[21] == first_ch:
                        g.write(line)
            g.write("END\n")
        moved_eval = q_only
        nfrag = sum(1 for l in mat.read_text().splitlines() if l.startswith("------ The rotation matrix")) if mat.exists() else 1
        row["n_bodies"] = str(max(1, nfrag))
    else:
        if not mat.exists():
            row["status"], row["error_detail"] = "NO_OUTPUT", first_err_line(res["out"] + "\n" + res["err"])
            return row
        rot, trans = parse_tm_matrix(mat)
        if len(rot) != 3:
            row["status"], row["error_detail"] = "NO_OUTPUT", "Could not parse rotation matrix"
            return row
        moved_eval = wd / "moved.pdb"
        apply_matrix_pdb(qpath, moved_eval, rot, trans)
        row["n_bodies"] = "1"
    sc = score_unified(moved_eval, tpath, lnorm)
    if sc:
        row["tm_unified"] = f"{sc['tm']:.4f}"
        if kind == "flexible":
            row["tm_flex"] = f"{sc['tm']:.4f}"
            row["tm_rigid"] = "NA"
        else:
            row["tm_rigid"] = f"{sc['tm']:.4f}"
            row["tm_flex"] = f"{sc['tm']:.4f}"
        row["n_aligned"] = str(own.get("aligned", sc["aligned"]))
        row["n_close_5a"] = str(sc["close"])
        row["rmsd_core"] = f"{sc['rmsd_close']:.2f}" if sc["rmsd_close"] is not None else (f"{own['rmsd']:.2f}" if "rmsd" in own else "")
    if "tm_native" in own:
        row["tm_native"] = f"{own['tm_native']:.4f}"
    return row


def run_foldseek(pair, qpath, tpath, lq, lt, wd, core, method, mode):
    row = base_row(pair, lq, lt, method, "rigid")
    lnorm = min(lq, lt)
    out_m8 = wd / "aln.m8"
    tmp_d = wd / "tmp"
    shutil.rmtree(tmp_d, ignore_errors=True)
    cmd = [
        FOLDSEEK, "easy-search", qpath, tpath, out_m8, tmp_d,
        "--exhaustive-search", "1", "-e", "inf",
        "--alignment-type", str(mode),
        "--format-output", FOLDSEEK_COLS,
        "--threads", "1", "-v", "1",
    ]
    res = run_timed(cmd, wd, "run", core=core)
    shutil.rmtree(tmp_d, ignore_errors=True)
    row["cpu_s"] = f"{res['cpu_s']:.3f}" if res["cpu_s"] is not None else ""
    row["wall_s"] = f"{res['wall_s']:.3f}" if res["wall_s"] is not None else ""
    row["peak_ram_mb"] = f"{res['ram_mb']:.1f}" if res["ram_mb"] is not None else ""
    if res["timed_out"] or res["rc"] != 0:
        row["status"], row["error_detail"] = classify_failure(res)
        return row
    lines = [l for l in out_m8.read_text().strip().splitlines() if l] if out_m8.exists() else []
    if not lines:
        row["status"], row["error_detail"] = "NO_HIT", "Foldseek returned 0 hits (exhaustive -e inf)"
        return row
    f = dict(zip(FOLDSEEK_COLS.split(","), lines[0].split("\t")))
    u = [float(x) for x in f["u"].split(",")]
    tr = [float(x) for x in f["t"].split(",")]
    rot = [u[0:3], u[3:6], u[6:9]]
    rt = [[rot[j][i] for j in range(3)] for i in range(3)]
    ti = [-sum(rt[i][k] * tr[k] for k in range(3)) for i in range(3)]
    moved = wd / "moved.pdb"
    apply_matrix_pdb(qpath, moved, rt, ti)
    sc = score_unified(moved, tpath, lnorm)
    qlen, tlen = int(f["qlen"]), int(f["tlen"])
    own_tm = float(f["qtmscore"]) if qlen <= tlen else float(f["ttmscore"])
    if sc:
        row["tm_unified"] = f"{sc['tm']:.4f}"
        row["tm_rigid"] = f"{sc['tm']:.4f}"
        row["tm_flex"] = f"{sc['tm']:.4f}"
        row["n_close_5a"] = str(sc["close"])
        row["rmsd_core"] = f"{sc['rmsd_close']:.2f}" if sc["rmsd_close"] is not None else f"{float(f['rmsd']):.2f}"
    row["tm_native"] = f"{own_tm:.4f}"
    row["n_bodies"] = "1"
    row["n_aligned"] = f["alnlen"]
    row["evalue"] = f["evalue"]
    row["prob"] = f["prob"]
    return row


def run_kpax(pair, qpath, tpath, lq, lt, wd, core, flex):
    method = "KPAX flexible" if flex else "KPAX"
    kind = "flexible" if flex else "rigid"
    row = base_row(pair, lq, lt, method, kind)
    lnorm = min(lq, lt)
    n1, n2 = Path(qpath).stem, Path(tpath).stem
    for n, p in ((n1, qpath), (n2, tpath)):
        dst = wd / f"{n}.pdb"
        if not dst.exists():
            os.symlink(Path(p).resolve(), dst)
    shutil.rmtree(wd / "kpax_results", ignore_errors=True)
    cmd = [KPAX, "-flex" if flex else "-rigid", *KPAX_OPTS, f"{n2}.pdb", f"{n1}.pdb"]
    res = run_timed(cmd, wd, "run", core=core, cwd=wd)
    row["cpu_s"] = f"{res['cpu_s']:.3f}" if res["cpu_s"] is not None else ""
    row["wall_s"] = f"{res['wall_s']:.3f}" if res["wall_s"] is not None else ""
    row["peak_ram_mb"] = f"{res['ram_mb']:.1f}" if res["ram_mb"] is not None else ""
    moved = wd / "kpax_results" / f"{n1}_{n2}{'_flex' if flex else ''}.pdb"
    if res["timed_out"] or res["rc"] != 0 or not moved.exists():
        row["status"], row["error_detail"] = classify_failure(res)
        return row
    sc = score_unified(moved, tpath, lnorm)
    if sc:
        row["tm_unified"] = f"{sc['tm']:.4f}"
        if flex:
            row["tm_flex"] = f"{sc['tm']:.4f}"
            row["tm_rigid"] = "NA"
        else:
            row["tm_rigid"] = f"{sc['tm']:.4f}"
            row["tm_flex"] = f"{sc['tm']:.4f}"
        row["n_close_5a"] = str(sc["close"])
        row["rmsd_core"] = f"{sc['rmsd_close']:.2f}" if sc["rmsd_close"] is not None else ""
        row["n_aligned"] = str(sc["aligned"])
    # Parse KPAX stdout table
    lines = res["out"].splitlines()
    k = next((i for i, x in enumerate(lines) if x.strip().startswith("Rank") and "T-Score" in x), None)
    if k is not None and k + 2 < len(lines):
        head = lines[k].split()
        vals = lines[k + 2].split()
        d = dict(zip(head, vals))
        if "T-Score" in d:
            row["tm_native"] = d["T-Score"]
        if "N/*" in d:
            row["n_aligned"] = d["N/*"]
        if flex and "Seg" in d:
            row["n_bodies"] = d["Seg"]
        else:
            row["n_bodies"] = "1"
    else:
        row["n_bodies"] = "1"
    return row


def _read_atom_ca_lines(pdb_path):
    out, old_res, has_ca = [], None, False
    for line in open(pdb_path):
        if line.startswith("ENDMDL"):
            break
        if line.startswith("ATOM"):
            rk = line[22:27]
            if rk != old_res:
                old_res = rk
                has_ca = False
            if line[12:16].strip() == "CA" and not has_ca:
                out.append(line)
                has_ca = True
    return out


def _extract_fatcat_moved_chainB(twist_pdb, orig_q_pdb, out_pdb):
    orig_ca = _read_atom_ca_lines(orig_q_pdb)
    b_ca = [
        (l[30:38], l[38:46], l[46:54])
        for l in open(twist_pdb)
        if l.startswith("ATOM") and l[21] == "B" and l[12:16].strip() == "CA"
    ]
    assert len(b_ca) == len(orig_ca), f"CA mismatch {len(b_ca)} vs {len(orig_ca)}"
    with open(out_pdb, "w") as g:
        for line, (x, y, z) in zip(orig_ca, b_ca):
            g.write(f"{line[:30]}{x}{y}{z}{line[54:]}")
        g.write("END\n")


def run_fatcat(pair, qpath, tpath, lq, lt, wd, core, flex):
    method = "FATCAT flexible" if flex else "FATCAT rigid"
    kind = "flexible" if flex else "rigid"
    row = base_row(pair, lq, lt, method, kind)
    lnorm = min(lq, lt)
    p1 = wd / "p1.pdb"
    p2 = wd / "p2.pdb"
    for dst, src in ((p1, tpath), (p2, qpath)):
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(Path(src).resolve(), dst)
    for stale in wd.glob("out.*"):
        stale.unlink()
    cmd = [FATCAT_BIN, "-p1", "p1.pdb", "-p2", "p2.pdb", "-o", "out", "-t", "-q"]
    if not flex:
        cmd.append("-r")
    res = run_timed(cmd, wd, "run", core=core, cwd=wd, env={"FATCAT": str(FATCAT_DIR)})
    row["cpu_s"] = f"{res['cpu_s']:.3f}" if res["cpu_s"] is not None else ""
    row["wall_s"] = f"{res['wall_s']:.3f}" if res["wall_s"] is not None else ""
    row["peak_ram_mb"] = f"{res['ram_mb']:.1f}" if res["ram_mb"] is not None else ""
    twist_pdb = wd / "out.opt.twist.pdb"
    if res["timed_out"] or res["rc"] != 0 or not twist_pdb.exists():
        row["status"], row["error_detail"] = classify_failure(res)
        return row
    moved = wd / "moved.pdb"
    _extract_fatcat_moved_chainB(twist_pdb, qpath, moved)
    sc = score_unified(moved, tpath, lnorm)
    if sc:
        row["tm_unified"] = f"{sc['tm']:.4f}"
        if flex:
            row["tm_flex"] = f"{sc['tm']:.4f}"
            row["tm_rigid"] = "NA"
        else:
            row["tm_rigid"] = f"{sc['tm']:.4f}"
            row["tm_flex"] = f"{sc['tm']:.4f}"
        row["n_close_5a"] = str(sc["close"])
        row["rmsd_core"] = f"{sc['rmsd_close']:.2f}" if sc["rmsd_close"] is not None else ""
    m = re.search(
        r"Twists\s+(\d+).*?opt-equ\s+(\d+)\s+opt-rmsd\s+([\d.]+).*?Score\s+([-\d.]+)",
        res["out"],
    )
    m2 = re.search(r"P-value\s+(\S+)", res["out"])
    if m:
        row["n_bodies"] = str(int(m.group(1)) + 1) if flex else "1"
        row["n_aligned"] = m.group(2)
        row["tm_native"] = f"Score={m.group(4)}"
    if m2:
        row["prob"] = m2.group(1)
    for p in wd.glob("out.*"):
        p.unlink()
    return row


def run_reseek(pair, qpath, tpath, lq, lt, wd, core):
    row = base_row(pair, lq, lt, "Reseek", "rigid")
    lnorm = min(lq, lt)
    for n, p in (("s1", qpath), ("s2", tpath)):
        dst = wd / f"{n}.pdb"
        if not dst.exists():
            os.symlink(Path(p).resolve(), dst)
    tot_cpu, tot_wall, max_ram = 0.0, 0.0, 0.0
    for n in ("s1", "s2"):
        r = run_timed(
            [RESEEK, "-convert", f"{n}.pdb", "-bcb", f"{n}.bcb", "-fasta", f"{n}.fa",
             "-minchainlength", "1", "-threads", "1", "-log", f"convert_{n}.log"],
            wd, f"convert_{n}", core=core, cwd=wd,
        )
        tot_cpu += r["cpu_s"] or 0.0
        tot_wall += r["wall_s"] or 0.0
        max_ram = max(max_ram, r["ram_mb"] or 0.0)
        if r["timed_out"] or r["rc"] != 0 or not (wd / f"{n}.bcb").exists():
            row["cpu_s"], row["wall_s"], row["peak_ram_mb"] = f"{tot_cpu:.3f}", f"{tot_wall:.3f}", f"{max_ram:.1f}"
            row["status"], row["error_detail"] = classify_failure(r)
            return row
    cols = "query+target+qlo+qhi+tlo+thi+ql+tl+pvalue+evalue+qrow+trow"
    hit = None
    last_r = None
    for mode, extra in [("sensitive", ["-sensitive"]), ("sensitive_mints", ["-sensitive", "-mints", "-1000000"]),
                        ("verysensitive_mints", ["-verysensitive", "-mints", "-1000000"])]:
        out = wd / f"hits.{mode}.tsv"
        r = run_timed(
            [RESEEK, "-search", "s1.bcb", "-db", "s2.bcb", *extra, "-stats", "fold",
             "-pvalue", "1", "-minchainlength", "1", "-threads", "1",
             "-columns", cols, "-output", out.name, "-log", f"search.{mode}.log"],
            wd, f"search_{mode}", core=core, cwd=wd,
        )
        last_r = r
        tot_cpu += r["cpu_s"] or 0.0
        tot_wall += r["wall_s"] or 0.0
        max_ram = max(max_ram, r["ram_mb"] or 0.0)
        if r["timed_out"] or r["rc"] != 0:
            row["cpu_s"], row["wall_s"], row["peak_ram_mb"] = f"{tot_cpu:.3f}", f"{tot_wall:.3f}", f"{max_ram:.1f}"
            row["status"], row["error_detail"] = classify_failure(r)
            return row
        rows = [x.rstrip("\n").split("\t") for x in open(out)] if out.exists() else []
        if rows:
            hit = rows[0]
            break
    row["cpu_s"], row["wall_s"], row["peak_ram_mb"] = f"{tot_cpu:.3f}", f"{tot_wall:.3f}", f"{max_ram:.1f}"
    if hit is None:
        row["status"], row["error_detail"] = "NO_HIT", "Reseek reported 0 alignments (even -verysensitive -mints -1e6)"
        return row
    _, _, qlo, _, tlo, _, _, _, pvalue, evalue, qrow, trow = hit
    # Map residues and Kabsch superpose aligned C-alpha
    def read_res_ca(pdb_p):
        res = []
        for l in open(pdb_p):
            if l.startswith("ATOM") and l[12:16] == " CA ":
                res.append((THREE.get(l[17:20], "X"), [float(l[30:38]), float(l[38:46]), float(l[46:54])]))
        return res
    r1, r2 = read_res_ca(qpath), read_res_ca(tpath)
    seq1 = "".join(x.strip() for x in open(wd / "s1.fa") if not x.startswith(">"))
    seq2 = "".join(x.strip() for x in open(wd / "s2.fa") if not x.startswith(">"))
    def mapping(s_fa, r_pdb):
        sm = difflib.SequenceMatcher(None, s_fa, "".join(c for c, _ in r_pdb), autojunk=False)
        return {a + k: b + k for a, b, n in sm.get_matching_blocks() for k in range(n)}
    m1, m2 = mapping(seq1, r1), mapping(seq2, r2)
    i, j, idx = int(qlo) - 1, int(tlo) - 1, []
    for x, y in zip(qrow, trow):
        if x != "-" and y != "-" and i in m1 and j in m2:
            idx.append((m1[i], m2[j]))
        i += x != "-"
        j += y != "-"
    if len(idx) < 3:
        row["status"], row["error_detail"] = "NO_HIT", f"Only {len(idx)} mapped C-alpha pairs"
        return row
    P = np.array([r1[a][1] for a, _ in idx])
    Q = np.array([r2[b][1] for _, b in idx])
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    tvec = qc - R @ pc
    moved = wd / "moved.pdb"
    apply_matrix_pdb(qpath, moved, R.tolist(), tvec.tolist())
    sc = score_unified(moved, tpath, lnorm)
    if sc:
        row["tm_unified"] = f"{sc['tm']:.4f}"
        row["tm_rigid"] = f"{sc['tm']:.4f}"
        row["tm_flex"] = f"{sc['tm']:.4f}"
        row["n_close_5a"] = str(sc["close"])
        row["rmsd_core"] = f"{sc['rmsd_close']:.2f}" if sc["rmsd_close"] is not None else ""
    row["n_bodies"] = "1"
    row["n_aligned"] = str(len(idx))
    row["evalue"] = evalue
    row["prob"] = pvalue
    return row


def run_dali(pair, qpath, tpath, lq, lt, wd, core):
    row = base_row(pair, lq, lt, "DALI", "rigid")
    lnorm = min(lq, lt)
    tot_cpu, tot_wall, max_ram = 0.0, 0.0, 0.0
    aln_wd = wd / "align"
    shutil.rmtree(aln_wd, ignore_errors=True)
    (aln_wd / "DAT1").mkdir(parents=True)
    (aln_wd / "DAT2").mkdir(parents=True)

    # Import query (p000) and target (t000) using SHORT relative --dat ./DAT (DALI Fortran 80-char path limit!)
    for tag, pdbid, src, drel in [("q", "p000", qpath, "DAT1"), ("t", "t000", tpath, "DAT2")]:
        sub = wd / f"imp_{tag}"
        shutil.rmtree(sub, ignore_errors=True)
        (sub / "DAT").mkdir(parents=True)
        shutil.copy2(src, sub / "input.pdb")
        r = run_timed(
            ["perl", str(DALI_HOME / "bin/import.pl"), "--pdbfile", "input.pdb",
             "--pdbid", pdbid, "--dat", "./DAT", "--clean"],
            wd, f"import_{tag}", core=core, cwd=sub,
        )
        tot_cpu += r["cpu_s"] or 0.0
        tot_wall += r["wall_s"] or 0.0
        max_ram = max(max_ram, r["ram_mb"] or 0.0)
        dat_file = sub / "DAT" / f"{pdbid}A.dat"
        log_txt = r["err"] + "\n" + r["out"]
        f_err = re.search(r"Fortran runtime error:[^\n]+|STOP[^\n]+|Segmentation fault[^\n]*", log_txt)
        if r["timed_out"] or r["rc"] != 0 or f_err or not dat_file.exists():
            row["cpu_s"], row["wall_s"], row["peak_ram_mb"] = f"{tot_cpu:.3f}", f"{tot_wall:.3f}", f"{max_ram:.1f}"
            if f_err:
                msg = f_err.group(0).strip()
                st = "ARRAY_LIMIT" if "upper bound" in msg or "Index" in msg else "CRASH"
                row["status"], row["error_detail"] = f"IMPORT_{st}", msg
            else:
                st, det = classify_failure(r)
                row["status"], row["error_detail"] = f"IMPORT_{st}", det
            return row
        shutil.copy2(dat_file, aln_wd / drel / f"{pdbid}A.dat")

    # Align p000A vs t000A with relative ./DAT1 and ./DAT2
    r = run_timed(
        ["perl", str(DALI_HOME / "bin/dali.pl"), "--cd1", "p000A", "--cd2", "t000A",
         "--dat1", "./DAT1", "--dat2", "./DAT2", "--np", "1",
         "--outfmt", "summary,equivalences,transrot"],
        wd, "dali_align", core=core, cwd=aln_wd,
    )
    tot_cpu += r["cpu_s"] or 0.0
    tot_wall += r["wall_s"] or 0.0
    max_ram = max(max_ram, r["ram_mb"] or 0.0)
    row["cpu_s"], row["wall_s"], row["peak_ram_mb"] = f"{tot_cpu:.3f}", f"{tot_wall:.3f}", f"{max_ram:.1f}"

    out_txt = aln_wd / "p000A.txt"
    log_txt = r["err"] + "\n" + r["out"]
    f_err = re.search(r"Fortran runtime error:[^\n]+|STOP[^\n]+|Segmentation fault[^\n]*|ERROR running[^\n]+", log_txt)
    if r["timed_out"]:
        row["status"], row["error_detail"] = f"TIMEOUT (>{TIMEOUT_S}s)", f"Exceeded {TIMEOUT_S}s single-core timeout"
        return row
    if f_err:
        msg = f_err.group(0).strip()
        row["status"] = "ARRAY_LIMIT" if ("upper bound" in msg or "Index" in msg) else "CRASH"
        row["error_detail"] = msg
        return row
    if r["rc"] != 0:
        row["status"], row["error_detail"] = classify_failure(r)
        return row
    if not out_txt.exists():
        row["status"], row["error_detail"] = "NO_OUTPUT", first_err_line(log_txt) or "dali.pl produced no p000A.txt"
        return row
    raw = out_txt.read_text(errors="replace")
    # Parse DALI summary + matrix
    z_score = rmsd = lali = None
    rot = [None, None, None]
    trans = [None, None, None]
    for line in raw.splitlines():
        m = re.match(r"^\s*\d+:\s+t000-A\s+([-\d.]+)\s+([-\d.]+)\s+(\d+)\s+(\d+)\s+(\d+)", line)
        if m:
            z_score, rmsd, lali = float(m.group(1)), float(m.group(2)), int(m.group(3))
        m2 = re.match(r'^-matrix\s+"p000-A\s+t000-A\s+U\(([123]),\.\)\s+(.*?)"\s*$', line)
        if m2:
            vals = [float(x) for x in m2.group(2).split()]
            rot[int(m2.group(1)) - 1] = vals[:3]
            trans[int(m2.group(1)) - 1] = vals[3]
    if z_score is None or any(x is None for x in rot):
        row["status"], row["error_detail"] = "NO_HIT", "DALI reported no hit / transform for t000A"
        return row
    moved = wd / "moved.pdb"
    apply_matrix_pdb(tpath, moved, rot, trans)  # DALI moves target onto query
    sc = score_unified(moved, qpath, lnorm)
    if sc:
        row["tm_unified"] = f"{sc['tm']:.4f}"
        row["tm_rigid"] = f"{sc['tm']:.4f}"
        row["tm_flex"] = f"{sc['tm']:.4f}"
        row["n_close_5a"] = str(sc["close"])
        row["rmsd_core"] = f"{sc['rmsd_close']:.2f}" if sc["rmsd_close"] is not None else f"{rmsd:.2f}"
    row["tm_native"] = f"Z={z_score:.1f}"
    row["n_bodies"] = "1"
    row["n_aligned"] = str(lali)
    return row


def run_one(pair, method_key, core):
    qpath = STRUCTS / f"{pair['q']}.pdb"
    tpath = STRUCTS / f"{pair['t']}.pdb"
    lq, lt = count_ca(qpath), count_ca(tpath)
    wd = RUNS / pair["pair_id"] / method_key
    wd.mkdir(parents=True, exist_ok=True)
    if method_key == "icarus2":
        row = run_icarus2(pair, qpath, tpath, lq, lt, wd, core)
    elif method_key == "tmalign":
        row = run_tm_or_us(pair, qpath, tpath, lq, lt, wd, core, "TM-align", TMALIGN)
    elif method_key == "usalign":
        row = run_tm_or_us(pair, qpath, tpath, lq, lt, wd, core, "US-align", USALIGN)
    elif method_key == "usalign_flex":
        row = run_tm_or_us(pair, qpath, tpath, lq, lt, wd, core, "US-align (flex)", USALIGN, extra=("-mm", "7"))
    elif method_key == "foldseek_3di":
        row = run_foldseek(pair, qpath, tpath, lq, lt, wd, core, "Foldseek (3Di+AA)", 2)
    elif method_key == "foldseek_tm":
        row = run_foldseek(pair, qpath, tpath, lq, lt, wd, core, "Foldseek (TM)", 1)
    elif method_key == "lolalign":
        row = run_foldseek(pair, qpath, tpath, lq, lt, wd, core, "LoL-align", 3)
    elif method_key == "dali":
        row = run_dali(pair, qpath, tpath, lq, lt, wd, core)
    elif method_key == "kpax":
        row = run_kpax(pair, qpath, tpath, lq, lt, wd, core, flex=False)
    elif method_key == "kpax_flex":
        row = run_kpax(pair, qpath, tpath, lq, lt, wd, core, flex=True)
    elif method_key == "fatcat_rigid":
        row = run_fatcat(pair, qpath, tpath, lq, lt, wd, core, flex=False)
    elif method_key == "fatcat_flex":
        row = run_fatcat(pair, qpath, tpath, lq, lt, wd, core, flex=True)
    elif method_key == "reseek":
        row = run_reseek(pair, qpath, tpath, lq, lt, wd, core)
    else:
        raise ValueError(method_key)
    (wd / "result.json").write_text(json.dumps(row, indent=2))
    print(
        f"[{pair['pair_id']:11s}] {row['method']:17s} -> {row['status']:16s} "
        f"TM={row['tm_unified'] or '-':>6s} B={row['n_bodies'] or '-':>2s} "
        f"CPU={row['cpu_s'] or '-':>7s}s RAM={row['peak_ram_mb'] or '-':>6s}MB "
        f"{row['error_detail'][:65]}",
        flush=True,
    )
    return row


def write_tsv(all_rows):
    pair_order = {p["pair_id"]: i for i, p in enumerate(PAIRS)}
    method_order = {
        "ICARUS2": 0, "TM-align": 1, "US-align": 2, "US-align (flex)": 3,
        "Foldseek (3Di+AA)": 4, "Foldseek (TM)": 5, "LoL-align": 6,
        "DALI": 7, "KPAX": 8, "KPAX flexible": 9,
        "FATCAT rigid": 10, "FATCAT flexible": 11, "Reseek": 12,
    }
    rows = sorted(all_rows, key=lambda r: (pair_order[r["pair_id"]], method_order[r["method"]]))
    fields = [
        "pair_id", "pair_label", "query", "target", "L_q", "L_t",
        "method", "kind", "status", "error_detail",
        "tm_unified", "tm_rigid", "tm_flex", "tm_native",
        "n_bodies", "n_aligned", "n_close_5a", "rmsd_core",
        "evalue", "prob", "cpu_s", "wall_s", "peak_ram_mb",
    ]
    out_tsv = BASE / "results.tsv"
    with open(out_tsv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return out_tsv


def main():
    all_rows = []
    # Phase 1: ICARUS2 strictly serial on dedicated physical core 2 (zero contention!)
    print("=== PHASE 1: ICARUS2 (5 pairs, serial on physical core 2) ===", flush=True)
    for pair in PAIRS:
        rj = RUNS / pair["pair_id"] / "icarus2" / "result.json"
        if rj.exists():
            row = json.loads(rj.read_text())
            print(f"[{pair['pair_id']:11s}] ICARUS2 (cached)  -> {row['status']:16s} TM={row['tm_unified']} B={row['n_bodies']} CPU={row['cpu_s']}s RAM={row['peak_ram_mb']}MB", flush=True)
            all_rows.append(row)
        else:
            all_rows.append(run_one(pair, "icarus2", core=2))
    write_tsv(all_rows)

    # Phase 2: All 12 competitors across 10 dedicated physical cores (CPUs 2..11 = 10 distinct physical cores!)
    # Each job borrows an exclusive physical core from core_pool; max 4 concurrent FATCAT 2.0 processes.
    competitors = [
        "foldseek_3di", "foldseek_tm", "lolalign", "reseek",
        "kpax", "kpax_flex",
        "tmalign", "usalign", "usalign_flex",
        "dali", "fatcat_rigid", "fatcat_flex",
    ]
    jobs = [(pair, mk) for mk in competitors for pair in PAIRS]
    physical_cores = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    core_pool = queue.Queue()
    for c in physical_cores:
        core_pool.put(c)
    fatcat_sem = threading.Semaphore(4)
    lock = threading.Lock()

    def worker(pair, mk):
        rj = RUNS / pair["pair_id"] / mk / "result.json"
        if rj.exists():
            row = json.loads(rj.read_text())
            print(f"[{pair['pair_id']:11s}] {row['method']:17s} (cached) -> {row['status']:16s} TM={row['tm_unified'] or '-':>6s} CPU={row['cpu_s'] or '-':>7s}s", flush=True)
            return row
        is_fatcat = mk.startswith("fatcat")
        if is_fatcat:
            fatcat_sem.acquire()
        c = core_pool.get()
        try:
            return run_one(pair, mk, core=c)
        finally:
            core_pool.put(c)
            if is_fatcat:
                fatcat_sem.release()

    print(f"\n=== PHASE 2: {len(jobs)} competitor runs on {len(physical_cores)} dedicated physical cores (timeout={TIMEOUT_S}s) ===", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(physical_cores)) as ex:
        futs = [ex.submit(worker, pair, mk) for pair, mk in jobs]
        for fut in concurrent.futures.as_completed(futs):
            row = fut.result()
            with lock:
                all_rows.append(row)
                write_tsv(all_rows)

    out_tsv = write_tsv(all_rows)
    print(f"\nALL DONE! Wrote {len(all_rows)} rows to {out_tsv}", flush=True)


if __name__ == "__main__":
    main()
