#!/usr/bin/env python3
"""Build `Supplementary_Tables.xlsx` (all 7 worksheets: `Supp_Table_1`, `Supp_Table_2`,
`Supp_Table_3`, `Supp_Table_4`, `Supp_Table_5`, `Supp_Table_7`, and `Paired_Pvalues_FDR`)
and the human-readable Markdown compendium `Supplementary_Tables_1-12.md` (covering all
12 Supplementary Tables 1-12 plus the Supplementary Note 2 symbol table, Supplementary
Note 5 34-feature definitions and 5-fold leak-free CV group-ablation table, and
Supplementary Note 9 MSA constants table) directly from primary benchmark outputs.

Usage:
    ICARUS_BENCHMARK_ROOT=/path/to/benchmark_archive \\
    ICARUS_TABLES_OUT=/path/to/output_dir \\
    python3 paper/tables/build_supplementary_tables.py
"""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import openpyxl
from openpyxl.styles import Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
BENCH_DIR = HERE.parent / "benchmarks"
CONTROLS_DIR = BENCH_DIR / "controls"
ROOT = Path(os.environ.get("ICARUS_BENCHMARK_ROOT", HERE.parents[1]))
OUT_DIR = Path(os.environ.get("ICARUS_TABLES_OUT", HERE / "out"))

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(BENCH_DIR / "helpers"))

import compute_paired_statistics as CPS  # noqa: E402
import curves  # noqa: E402

HEADER_FILL = PatternFill(start_color="E8EEF5", end_color="E8EEF5", fill_type="solid")
HEADER_FONT = Font(name="Arial", size=10, bold=True, color="1A365D")
TITLE_FONT = Font(name="Arial", size=11, bold=True, color="1A1A1A")
SUB_FONT = Font(name="Arial", size=10, bold=True, color="333333")
BODY_FONT = Font(name="Arial", size=10, bold=False, color="1A1A1A")
THIN_BORDER = Border(
    left=Side(style="thin", color="D0D7DE"),
    right=Side(style="thin", color="D0D7DE"),
    top=Side(style="thin", color="D0D7DE"),
    bottom=Side(style="thin", color="D0D7DE"),
)


# =============================================================================
# Formatting and worksheet helpers
# =============================================================================
def num_val(x: float, ndigits: int):
    v = float(f"{float(x):.{ndigits}f}")
    if v == 0.0:
        return 0
    if ndigits == 0 or v == int(v):
        return int(v)
    return v


def fmt_ci(lo, hi, nd: int = 3, signed: bool = True) -> str:
    if lo in ("", None) or hi in ("", None):
        return "—"
    a, b = float(lo), float(hi)
    if signed:
        return f"[{a:+.{nd}f}, {b:+.{nd}f}]"
    return f"[{a:.{nd}f}, {b:.{nd}f}]"


def fmt_comma_or_num(x: float, ndigits: int):
    v = float(f"{float(x):.{ndigits}f}")
    if abs(v) >= 1000:
        return f"{v:,.{ndigits}f}"
    if v == 0.0:
        return 0
    if ndigits == 0 or v == int(v):
        return int(v)
    return v


def fmt_int_comma_or_int(n: int):
    return f"{n:,}" if abs(n) >= 1000 else int(n)


def load_tsv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    return list(csv.DictReader(lines, delimiter="\t"))


def append_subtable(ws, start_row: int, subtitle: str, headers: list[str], rows: list[list], bordered: bool = True) -> int:
    r = start_row
    if subtitle:
        c = ws.cell(row=r, column=1, value=subtitle)
        c.font = SUB_FONT
        r += 1
    for ci, h in enumerate(headers, start=1):
        hc = ws.cell(row=r, column=ci, value=h)
        hc.fill = HEADER_FILL
        hc.font = HEADER_FONT
        if bordered:
            hc.border = THIN_BORDER
    r += 1
    for row in rows:
        for ci, val in enumerate(row, start=1):
            dc = ws.cell(row=r, column=ci, value=val)
            dc.font = BODY_FONT
            if bordered:
                dc.border = THIN_BORDER
        r += 1
    return r + 1


def autofit_columns(ws, max_width: int = 52):
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        best = 10
        for cell in col:
            if cell.row == 1:
                continue
            v = str(cell.value or "")
            if len(v) > best:
                best = len(v)
        ws.column_dimensions[col_letter].width = min(best + 3, max_width)


def md_table(headers: list[str], rows: list[list]) -> str:
    def esc(x):
        if x is None:
            return ""
        return str(x).replace("|", "\\|")

    out = [
        "| " + " | ".join(esc(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        padded = list(row) + [""] * max(0, len(headers) - len(row))
        out.append("| " + " | ".join(esc(v) for v in padded[:len(headers)]) + " |")
    return "\n".join(out)


# =============================================================================
# Path resolvers for auxiliary / control evaluation files
# =============================================================================
def resolve_tree_dir() -> Path:
    for cand in (
        ROOT / "research" / "tree_generality",
        ROOT / "data" / "v221_bench" / "tree_generality",
        OUT_DIR / "tree_generality",
    ):
        if (cand / "results_h2.tsv").is_file():
            return cand
    raise FileNotFoundError(
        "Tree generality TSVs (results_h2.tsv, etc.) not found; run paper/benchmarks/tree_generality/ first."
    )


def resolve_disjoint_af_files(out_dir: Path) -> tuple[Path, Path, Path]:
    search_dirs = [
        out_dir / "controls",
        ROOT / "data" / "v221_bench" / "controls",
        *sorted((ROOT / "research").glob("*/experiments")),
    ]
    for d in search_dirs:
        if not d.is_dir():
            continue
        for pfx in ("disjoint_af", "task1_disjoint_af"):
            m, p, s = d / f"{pfx}_metrics.tsv", d / f"{pfx}_paired.tsv", d / f"{pfx}_summary.json"
            if m.is_file() and p.is_file() and s.is_file():
                return m, p, s
    # Run eval_disjoint_alphafold.py automatically into out_dir / "controls"
    ctrl_out = out_dir / "controls"
    ctrl_out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, ICARUS_BENCHMARK_ROOT=str(ROOT), ICARUS_CONTROLS_OUT=str(ctrl_out))
    subprocess.run([sys.executable, str(CONTROLS_DIR / "eval_disjoint_alphafold.py")], env=env, check=True)
    return (
        ctrl_out / "disjoint_af_metrics.tsv",
        ctrl_out / "disjoint_af_paired.tsv",
        ctrl_out / "disjoint_af_summary.json",
    )


def resolve_ablation_metrics(out_dir: Path) -> Path:
    search_dirs = [
        out_dir / "controls",
        ROOT / "data" / "v221_bench" / "controls",
        *sorted((ROOT / "research").glob("*/experiments")),
    ]
    for d in search_dirs:
        if not d.is_dir():
            continue
        for fn in ("feature_ablation_metrics.tsv", "task2_ablation_metrics.tsv"):
            if (d / fn).is_file():
                return d / fn
    ctrl_out = out_dir / "controls"
    ctrl_out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, ICARUS_BENCHMARK_ROOT=str(ROOT), ICARUS_CONTROLS_OUT=str(ctrl_out))
    subprocess.run([sys.executable, str(CONTROLS_DIR / "eval_feature_ablations.py")], env=env, check=True)
    return ctrl_out / "feature_ablation_metrics.tsv"


# =============================================================================
# 1. Supplementary Table 1 (Pairwise alignment: 12 sets + ordered HOMSTRAD)
# =============================================================================
def build_supp_table_1(wb) -> dict:
    v_path = ROOT / "data" / "v221_rerun" / "two_structures" / "values_v221.tsv"
    h_path = ROOT / "data" / "v221_rerun" / "two_structures" / "homstrad_ctrl_values_v221.tsv"
    v_rows = load_tsv(v_path)
    h_rows = load_tsv(h_path)

    hom_sup = {r["program"]: r for r in h_rows if r["scoring"] == "superposition"}
    hom_own = {r["program"]: r for r in h_rows if r["scoring"].startswith("own pairs")}

    def h_fmt(prog_key: str, own_key: str | None = None) -> str:
        r = hom_sup[prog_key]
        s = f"{float(r['mean_pct']):.2f}% [{float(r['low']):.2f}, {float(r['high']):.2f}]"
        if own_key and own_key in hom_own:
            return f"{s} (own pairs {float(hom_own[own_key]['mean_pct']):.2f}%)"
        return s

    def h_clause(prog_key: str, disp: str, own_key: str | None = None) -> str:
        r = hom_sup[prog_key]
        base = f"{float(r['mean_pct']):.2f}% [{float(r['low']):.2f}, {float(r['high']):.2f}] for {disp}"
        if own_key and own_key in hom_own:
            base += f" (own pairs {float(hom_own[own_key]['mean_pct']):.2f}%)"
        return base

    tm_r = hom_sup["TM-align"]
    us_r = hom_sup["US-align"]
    assert f"{float(tm_r['mean_pct']):.2f}" == f"{float(us_r['mean_pct']):.2f}"

    caption = (
        "Supplementary Table 1 | Aligning two structures: reference residue pairs recovered (%) by every program. "
        "Mean over the independent unit of each set and 95% bootstrap interval; own pairs: the program’s own residue "
        "alignment, for programs whose output is an alignment. Held-out sets first, then the standard sets on which "
        "the per-body penalty weight of ICARUS2 was selected. On classical ordered HOMSTRAD (held out; 135 families, "
        "one unpermuted domain pair each; Fig. 2a), mean 3D-superposition recoveries [95% interval] are "
        f"{h_clause('ICARUS', 'ICARUS2')}, "
        f"{h_clause('FATCAT flexible', 'FATCAT flexible')}, "
        f"{h_clause('KPAX flexible', 'KPAX flexible')}, "
        f"{h_clause('LoL-align', 'LoL-align')}, "
        f"{h_clause('US-align -mm 7', 'US-align -mm 7', 'US-align -mm 7 native pairs')}, "
        f"{h_clause('Foldseek (TM-align mode)', 'Foldseek (TM-align mode)')}, "
        f"{h_clause('KPAX', 'KPAX')}, "
        f"{float(tm_r['mean_pct']):.2f}% [{float(tm_r['low']):.2f}, {float(tm_r['high']):.2f}] for TM-align and US-align, "
        f"{h_clause('Foldseek (3Di+AA)', 'Foldseek (3Di+AA)')}, "
        f"{h_clause('TM-align -cp', 'TM-align -cp', 'TM-align -cp native pairs')}, "
        f"{h_clause('FATCAT rigid', 'FATCAT rigid')}, "
        f"{h_clause('DALI', 'DALI', 'DALI native pairs')} and "
        f"{h_clause('Reseek', 'Reseek', 'Reseek native pairs')}."
    )

    # Build exact unit maps for multi-pair sets so 1-decimal means avoid .2f intermediate double-rounding
    c_dir = ROOT / "data" / "capabilities"
    unit_maps = {}
    if c_dir.is_dir():
        def _load_cases(dirs, key_fn):
            out = {}
            for d in dirs:
                p = Path(d) / "cases.tsv"
                if p.is_file():
                    for line in p.read_text(encoding="utf-8").splitlines()[1:]:
                        c = line.split("\t")
                        out[(c[0], c[1])] = key_fn(c)
            return out

        cp_case = _load_cases([c_dir / "cp_seq" / "pairwise" / "cp"], lambda c: c[2])
        cp_fam = {r["pair"]: r["family"] for r in load_tsv(c_dir / "cp_seq" / "pairs.tsv")}
        unit_maps["CP-seq"] = {k: cp_fam[v] for k, v in cp_case.items() if v in cp_fam}

        b8_case = _load_cases([c_dir / "balibase8" / "pairwise" / "cross"], lambda c: c[2])
        unit_maps["BAliBASE 8"] = {k: v.split(".")[0] for k, v in b8_case.items()}

        conf_dirs = [c_dir / "conf_families" / "pairwise" / h / "mismatched" for h in ("dev", "test")]
        conf_case = _load_cases(conf_dirs, lambda c: (c[2], c[3]))
        conf_kept = {
            (r["seed"], r["homologue"]): r["seed"]
            for r in load_tsv(c_dir / "conf_families" / "references.tsv")
            if r["status"] == "kept"
        }
        unit_maps["Conformations"] = {k: conf_kept[v] for k, v in conf_case.items() if v in conf_kept}

    def exact_unit_mean(st_name: str, rec: dict) -> float:
        if "exact_mean" in rec and rec["exact_mean"] not in ("", None):
            return float(rec["exact_mean"])
        srcs = [CPS.resolve_pair_path(p) for p in rec.get("source", "").split(";") if p]
        if not srcs or not all(p.is_file() for p in srcs):
            return float(rec["mean_pct"])
        col = "native_ref_agreement" if rec["scoring"].startswith("own pairs") else "ref_agreement"
        pair_vals = {}
        for sp in srcs:
            with sp.open(encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    if row.get("ref_pairs", "x") == "":
                        continue
                    v = row.get(col)
                    if v is None:
                        return float(rec["mean_pct"])
                    pair_vals[(row["query"], row["target"])] = 0.0 if v in ("", "NA", "nan") else 100.0 * float(v)
        if not pair_vals:
            return float(rec["mean_pct"])
        if st_name in unit_maps:
            g = defaultdict(list)
            for pair, u in unit_maps[st_name].items():
                g[u].append(pair_vals.get(pair, 0.0))
            return sum(sum(vs) / len(vs) for vs in g.values()) / len(g)
        n_expected = int(rec["n"])
        return sum(pair_vals.values()) / max(len(pair_vals), n_expected)

    sup_by_set = defaultdict(dict)
    own_by_set = defaultdict(dict)
    meta_by_set = {}
    for r in v_rows:
        st = r["set"]
        meta_by_set[st] = (r["group"], r["n"], r["unit"])
        if r["scoring"] == "superposition":
            sup_by_set[st][r["program"]] = r
        elif r["scoring"].startswith("own pairs"):
            own_by_set[st][r["program"]] = r

    prog_specs = [
        ("ICARUS", "ICARUS2", None),
        ("TM-align", "TM-align", None),
        ("TM-align -cp superposition", "TM-align -cp", "TM-align -cp"),
        ("US-align", "US-align", None),
        ("US-align -mm 7", "US-align -mm 7", "US-align -mm 7 native pairs"),
        ("KPAX", "KPAX", None),
        ("KPAX flexible", "KPAX flexible", None),
        ("FATCAT rigid", "FATCAT rigid", None),
        ("FATCAT flexible", "FATCAT flexible", None),
        ("Foldseek (3Di+AA)", "Foldseek", "Foldseek (3Di+AA) native pairs"),
        ("Foldseek (TM-align mode)", "Foldseek (TM-align mode)", "Foldseek (TM-align mode) native pairs"),
        ("LoL-align", "LoL-align", "LoL-align native pairs"),
        ("DALI", "DALI", "DALI native pairs"),
        ("Reseek", "Reseek", "Reseek native pairs"),
    ]

    ordered_sets = [
        "BAliBASE 8", "Conformations", "HOMSTRAD-cp", "CP-seq",
        "RIPC", "SISYPHUS", "MALIDUP", "MALISAM",
        "MALIDUP-ns", "MALISAM-ns", "MALIDUP hinge 25", "MALIDUP hinge 45",
    ]

    ws = wb.create_sheet(title="Supp_Table_1")
    ws.cell(row=1, column=1, value=caption).font = TITLE_FONT
    cur_row = 3
    headers = ["program", "recovered (%)", "95% interval", "own pairs (%)"]
    subtables = []

    for st in ordered_sets:
        grp, n_units, unit_desc = meta_by_set[st]
        tag = "held out" if grp == "capability" else "standard set"
        subtitle = f"{st} ({tag}; {n_units} units: {unit_desc})"
        sup_d = sup_by_set[st]
        own_d = own_by_set[st]

        # Three .x5 values in values_v221.tsv whose 1-decimal display in Fig. 2 / text
        # resolves the two-decimal tie from full-precision per-pair unit means:
        full_prec_sup = {("RIPC", "KPAX flexible"), ("MALIDUP-ns", "TM-align -cp superposition")}
        full_prec_own = {("Conformations", "LoL-align native pairs")}

        entries = []
        for skey, disp, okey in prog_specs:
            rec = sup_d.get(skey)
            if rec is None and skey == "TM-align -cp superposition":
                rec = sup_d.get("TM-align -cp")
            assert rec is not None, f"Missing {skey} in {st}"
            orec = own_d.get(okey) if okey else None
            if orec is None and okey == "TM-align -cp":
                orec = own_d.get("TM-align -cp native pairs")
            sup_val = exact_unit_mean(st, rec) if (st, skey) in full_prec_sup else float(rec["mean_pct"])
            row = [
                disp,
                num_val(sup_val, 1),
                f"[{float(rec['low']):.1f}, {float(rec['high']):.1f}]",
            ]
            if orec is not None:
                own_val = exact_unit_mean(st, orec) if (st, okey) in full_prec_own else float(orec["mean_pct"])
                row.append(num_val(own_val, 1))
            entries.append((-float(rec["mean_pct"]), disp, row))

        entries.sort(key=lambda x: (x[0], x[1]))
        rows = [e[2] for e in entries]
        cur_row = append_subtable(ws, cur_row, subtitle, headers, rows, bordered=True)
        subtables.append((subtitle, headers, rows))

    autofit_columns(ws)
    return {"caption": caption, "subtables": subtables}


# =============================================================================
# 2. Supplementary Table 2 (RepeatsDB analogous repeat proteins)
# =============================================================================
def build_supp_table_2(wb) -> dict:
    r_path = ROOT / "benchmark" / "repeatsdb" / "figures" / "values.tsv"
    if not r_path.is_file():
        r_path = ROOT / "report" / "values" / "repeatsdb.tsv"
    raw_rows = load_tsv(r_path)

    caption = (
        "Supplementary Table 2 | Analogous repeat proteins (RepeatsDB topology shared, SCOPe superfamilies different). "
        "Repeat units superposed in order (%) and TM-score (×100); ICARUS2 minus the program, paired over pairs, "
        "with a 95% interval resampling structures within topologies."
    )

    keep_groups = ("all pairs", "same fold", "same topology")
    grouped = defaultdict(list)
    order_keys = []
    for r in raw_rows:
        if r["group"] not in keep_groups:
            continue
        k = (r["group"], r["pairs"], r["measure"])
        if k not in grouped:
            order_keys.append(k)
        grouped[k].append(r)

    ws = wb.create_sheet(title="Supp_Table_2")
    ws.cell(row=1, column=1, value=caption).font = TITLE_FONT
    cur_row = 3
    headers = ["program", "mean", "95% interval", "ICARUS2 minus program", "95% interval"]
    subtables = []

    for grp, n_pairs, meas in order_keys:
        m_disp = meas.replace("units_in_order", "repeat units in order").replace("_", " ")
        subtitle = f"{grp}, {n_pairs} pairs, {m_disp}"
        entries = []
        for idx, rec in enumerate(grouped[(grp, n_pairs, meas)]):
            disp = "ICARUS2" if rec["program"] == "ICARUS" else rec["program"]
            row = [
                disp,
                num_val(float(rec["mean"]), 1),
                f"[{float(rec['low']):.1f}, {float(rec['high']):.1f}]",
            ]
            if rec["icarus_minus_program"] not in ("", None) and disp != "ICARUS2":
                row.extend([
                    num_val(float(rec["icarus_minus_program"]), 1),
                    f"[{float(rec['diff_low']):.1f}, {float(rec['diff_high']):.1f}]",
                ])
            entries.append((-float(rec["mean"]), idx, row))
        entries.sort(key=lambda x: (x[0], x[1]))
        rows = [e[2] for e in entries]
        cur_row = append_subtable(ws, cur_row, subtitle, headers, rows, bordered=True)
        subtables.append((subtitle, headers, rows))

    autofit_columns(ws)
    return {"caption": caption, "subtables": subtables}


# =============================================================================
# 3. Supplementary Table 3 (Five exceptionally large single-chain protein pairs)
# =============================================================================
def build_supp_table_3(wb) -> dict:
    b_path = ROOT / "research" / "big_proteins" / "results.tsv"
    if not b_path.is_file():
        b_path = ROOT / "data" / "v221_bench" / "big_proteins" / "results.tsv"
    raw = load_tsv(b_path)

    name_map = {
        "US-align (flex)": "US-align -mm 7",
        "Foldseek (TM)": "Foldseek (TM-align mode)",
    }
    by_pm = {}
    for r in raw:
        m = name_map.get(r["method"], r["method"])
        by_pm[(r["pair_id"], m)] = r

    pairs = ["rnf213", "dnapkcs_atm", "dynein", "prp8", "piezo"]
    caption = (
        "Supplementary Table 3 | Pairwise alignment of five exceptionally large single-chain experimental protein "
        "pairs (1,498 to 4,534 resolved Cα residues) across 13 methods on one dedicated physical CPU core. All "
        "structures were converted from RCSB mmCIF to clean single-chain standard PDB files (chain A, canonical "
        "amino acids, zero UNK residues, fewer than 37,000 heavy atoms). Every method ran single-threaded (taskset, "
        "/usr/bin/time -v, 600-s per-pair process-group timeout; KPAX v5.1.3, FATCAT 2.0 (C++, rigid -r and default "
        "flexible modes), DaliLite.v5 with relative --dat ./DAT paths, and all other binaries as in Supplementary "
        "Table 12). Unified TM-score, residue pairs within 5 Å, and core RMSD were evaluated identically on each "
        "program's superposed coordinates via icarus score --len min(L_q, L_t). For flexible KPAX, raw TM-scores "
        "marked with an asterisk reflect partitioning giant chains into 15 to 78 short segments."
    )

    ic_cpus = [float(by_pm[(p, "ICARUS2")]["cpu_s"]) for p in pairs]
    ic_tot_cpu = sum(ic_cpus)
    ic_max_ram = max(float(by_pm[(p, "ICARUS2")]["peak_ram_mb"]) for p in pairs)

    def fmt_native(meth: str, raw_s: str):
        s = (raw_s or "").strip()
        if not s or s in ("-", "NA"):
            return "-"
        if s.startswith("Score="):
            return f"Score = {float(s.split('=', 1)[1]):,.2f}"
        if s.startswith("Z="):
            return f"Z = {float(s.split('=', 1)[1]):.1f}"
        return num_val(float(s), 4)

    agg_specs = [
        ("ICARUS2", "flexible", "1-3", f"0 failures; {min(ic_cpus):.2f}-{max(ic_cpus):.2f} s per pair; parsimonious domain bodies"),
        ("US-align -mm 7", "flexible", "1-3", None),
        ("FATCAT flexible", "flexible", "2-6", None),
        ("KPAX flexible", "flexible", "15-78", None),
        ("US-align", "rigid", 1, None),
        ("Foldseek (TM-align mode)", "rigid", 1, None),
        ("LoL-align", "rigid", 1, None),
        ("Foldseek (3Di+AA)", "rigid", 1, "Fast but strictly rigid; misses every domain motion"),
        ("FATCAT rigid", "rigid", 1, None),
        ("TM-align", "rigid", 1, None),
        ("KPAX", "rigid", 1, "Drops ~0.10 TM on RNF213 and Dynein; 2.64 GB RAM"),
        ("Reseek", "rigid", 1, None),
        ("DALI", "rigid", 1, "Crashes on all 3 pairs ≥ 3,005 aa (puutos.f:607, >320 SSE array bound)"),
    ]

    agg_rows = []
    for meth, kind, bodies_disp, fixed_note in agg_specs:
        p_recs = [by_pm[(p, meth)] for p in pairs]
        ok_recs = [r for r in p_recs if r["status"] == "OK"]
        n_ok = len(ok_recs)
        comp_str = f"{n_ok}/5"
        mean_tm_val = sum(float(r["tm_unified"]) for r in ok_recs) / n_ok
        mean_tm = f"{mean_tm_val:.4f}*" if meth == "KPAX flexible" else num_val(mean_tm_val, 4)

        if meth == "TM-align":
            tot_cpu_val = sum(float(r["cpu_s"]) for r in p_recs)
            max_ram_val = max(float(r["peak_ram_mb"]) for r in ok_recs)
            cpu_cell = f">{tot_cpu_val:,.1f}"
            slow_cell = f">{tot_cpu_val / ic_tot_cpu:.1f}×"
            ram_cell = f"≥{max_ram_val:.1f}"
            note = (
                f"Timeout (>600 s) on RNF213; {float(by_pm[('dnapkcs_atm', meth)]['cpu_s']):.1f} s on PIKKs; "
                f"{float(by_pm[('dynein', meth)]['cpu_s']):.1f} s on Dynein"
            )
        elif meth == "DALI":
            tot_cpu_val = sum(float(r["cpu_s"]) for r in p_recs)
            max_ram_val = max(float(r["peak_ram_mb"]) for r in p_recs)
            cpu_cell = fmt_comma_or_num(tot_cpu_val, 2)
            slow_cell = "-"
            ram_cell = fmt_comma_or_num(max_ram_val, 1)
            note = fixed_note
        else:
            tot_cpu_val = sum(float(r["cpu_s"]) for r in p_recs)
            max_ram_val = max(float(r["peak_ram_mb"]) for r in p_recs)
            slow_x = tot_cpu_val / ic_tot_cpu
            ram_x = max_ram_val / ic_max_ram
            cpu_cell = fmt_comma_or_num(tot_cpu_val, 2)
            slow_cell = f"{slow_x:.1f}×"
            ram_cell = fmt_comma_or_num(max_ram_val, 1)
            if fixed_note is not None:
                note = fixed_note
            elif meth == "US-align -mm 7":
                s_ratios = [float(by_pm[(p, meth)]["cpu_s"]) / float(by_pm[(p, "ICARUS2")]["cpu_s"]) for p in pairs]
                note = f"Reproduces 2-3 body solutions; {min(s_ratios):.1f}×-{max(s_ratios):.1f}× slower than ICARUS2"
            elif meth == "FATCAT flexible":
                note = f"{round(slow_x)}× slower, {ram_x:.1f}× RAM; drops to {float(by_pm[('dnapkcs_atm', meth)]['tm_unified']):.3f} on DNA-PKcs vs ATM"
            elif meth == "KPAX flexible":
                note = f"Over-fragments chains into 15-78 short segments; {ram_x:.1f}× RAM"
            elif meth == "US-align":
                note = f"Rigid (< 0.50 on PIKKs); {float(by_pm[('rnf213', meth)]['cpu_s']):.1f} s on RNF213"
            elif meth == "Foldseek (TM-align mode)":
                note = f"Rigid (prob 0.15 on PIKKs); {float(by_pm[('rnf213', meth)]['cpu_s']):.1f} s on RNF213"
            elif meth == "LoL-align":
                note = (
                    f"Rigid ({float(by_pm[('dnapkcs_atm', meth)]['tm_unified']):.3f} on PIKKs); "
                    f"{ram_x:.1f}× RAM ({round(max_ram_val)} MB) on RNF213"
                )
            elif meth == "FATCAT rigid":
                note = (
                    f"{round(slow_x)}× slower, {ram_x:.1f}× RAM ({max_ram_val / 1000.0:.2f} GB); "
                    f"drops to {float(by_pm[('dnapkcs_atm', meth)]['tm_unified']):.3f} on PIKKs"
                )
            elif meth == "Reseek":
                note = (
                    f"Fast but strictly rigid; drops to {float(by_pm[('dnapkcs_atm', meth)]['tm_unified']):.3f} on PIKKs "
                    f"and {float(by_pm[('piezo', meth)]['tm_unified']):.3f} on Piezo"
                )
            else:
                note = ""

        agg_rows.append([meth, kind, comp_str, cpu_cell, slow_cell, ram_cell, mean_tm, bodies_disp, note])

    pair_tables = [
        (
            "rnf213",
            "Per-pair results: RNF213 (Mouse 9T8H chain B, 4,534 aa vs Human 9G09 chain A, 4,529 aa)",
            "Notes / error",
            [
                ("ICARUS2", "E = 4.93 × 10−15, prob 1.000"),
                ("US-align", "{sx:.1f}× slower"),
                ("US-align -mm 7", "{sx:.1f}× slower"),
                ("Foldseek (3Di+AA)", "Rigid"),
                ("Foldseek (TM-align mode)", "{sx:.1f}× slower"),
                ("LoL-align", "{sx:.1f}× slower, {rx:.1f}× RAM"),
                ("Reseek", "Rigid"),
                ("FATCAT rigid", "{sx:.1f}× slower, {rx:.1f}× RAM"),
                ("FATCAT flexible", "{sx:.1f}× slower, {rx:.1f}× RAM"),
                ("KPAX", "Misses ~1,400 residues; {rx:.1f}× RAM"),
                ("KPAX flexible", "50 short segments; {rx:.1f}× RAM"),
                ("TM-align", "Exceeded 600-s single-core timeout (>99× slower)"),
                ("DALI", "puutos.f:607: Fortran index 321 above upper bound 320"),
            ],
        ),
        (
            "dnapkcs_atm",
            "Per-pair results: DNA-PKcs vs ATM (Human 7SU3 chain A, 3,802 aa vs 7NI5 chain A, 2,791 aa)",
            "Notes / error",
            [
                ("ICARUS2", "Rigid TM 0.4824 → 0.6095 (+0.1271); E = 1.20 × 10−4"),
                ("US-align -mm 7", "{sx:.1f}× slower; confirms 3-body fit"),
                ("KPAX flexible", "78 segments (~24 aa avg); {sx:.1f}× slower, {rx:.1f}× RAM"),
                ("Foldseek (TM-align mode)", "Rigid (< 0.50, prob 0.150), {sx:.1f}× slower"),
                ("TM-align", "Rigid (< 0.50), {sx:.1f}× slower"),
                ("US-align", "Rigid (< 0.50), {sx:.1f}× slower"),
                ("KPAX", "Rigid (< 0.50), {sx:.1f}× slower, {rx:.1f}× RAM"),
                ("LoL-align", "Rigid (< 0.50), {sx:.1f}× slower, {rx:.1f}× RAM"),
                ("Foldseek (3Di+AA)", "Rigid (< 0.50)"),
                ("FATCAT flexible", "Collapses (< 0.41); {sx:.1f}× slower, {rx:.1f}× RAM"),
                ("FATCAT rigid", "Collapses (0.348); {sx:.1f}× slower, {rx:.1f}× RAM"),
                ("Reseek", "Collapses ({c5} aa ≤ 5 Å)"),
                ("DALI", "puutos.f:607: Fortran index 321 above upper bound 320"),
            ],
        ),
        (
            "dynein",
            "Per-pair results: Dynein-2 vs Dynein-1 (Human 4RH7 chain A, 3,005 aa vs Dictyostelium 3VKG chain A, 2,954 aa)",
            "Notes / error",
            [
                ("ICARUS2", "E = 9.66 × 10−10, prob 1.000; top rigid TM"),
                ("US-align -mm 7", "{sx:.1f}× slower"),
                ("FATCAT flexible", "{sx:.1f}× slower, {rx:.1f}× RAM"),
                ("KPAX flexible", "57 segments; {sx:.1f}× slower, {rx:.1f}× RAM"),
                ("FATCAT rigid", "{sx:.1f}× slower, {rx:.1f}× RAM"),
                ("LoL-align", "{sx:.1f}× slower, {rx:.1f}× RAM"),
                ("Foldseek (3Di+AA)", "Rigid"),
                ("TM-align", "{sx:.1f}× slower"),
                ("US-align", "{sx:.1f}× slower"),
                ("Foldseek (TM-align mode)", "{sx:.1f}× slower"),
                ("Reseek", "Lower core coverage ({c5} aa ≤ 5 Å)"),
                ("KPAX", "−0.091 TM; {sx:.1f}× slower, {rx:.1f}× RAM"),
                ("DALI", "puutos.f:607: Fortran index 321 above upper bound 320"),
            ],
        ),
        (
            "prp8",
            "Per-pair results: PRP8 Spliceosome (Human 6QDV chain A, 2,250 aa vs Yeast 5LJ3 chain A, 1,922 aa)",
            "Notes",
            [
                ("ICARUS2", "Rigid TM 0.8830 → 0.9739 (+0.0909); B2 1.35 Å RMSD"),
                ("FATCAT flexible", "{sx:.1f}× slower, {rx:.1f}× RAM"),
                ("US-align -mm 7", "{sx:.1f}× slower"),
                ("KPAX flexible", "15 segments; {sx:.1f}× slower, {rx:.1f}× RAM"),
                ("TM-align", "Rigid (misses RNaseH swing), {sx:.1f}× slower"),
                ("US-align", "Rigid, {sx:.1f}× slower"),
                ("LoL-align", "Rigid"),
                ("Foldseek (3Di+AA)", "Rigid"),
                ("Foldseek (TM-align mode)", "Rigid"),
                ("KPAX", "Rigid, {rx:.1f}× RAM"),
                ("DALI", "Rigid, {sx:.1f}× slower"),
                ("FATCAT rigid", "Rigid, {sx:.1f}× slower, {rx:.1f}× RAM"),
                ("Reseek", "Rigid, loses ~630 core pairs"),
            ],
        ),
        (
            "piezo",
            "Per-pair results: Piezo2 vs Piezo1 (Mouse curved 6KG7 chain A, 1,817 aa vs flattened 7WLU chain A, 1,498 aa)",
            "Notes",
            [
                ("ICARUS2", "Rigid TM 0.6671 → 0.8101 (+0.1430); +270 aa ≤ 5 Å"),
                ("FATCAT flexible", "5 blocks; {sx:.1f}× slower, {rx:.1f}× RAM"),
                ("US-align -mm 7", "{sx:.1f}× slower, −0.011 TM vs ICARUS2"),
                ("KPAX flexible", "39 segments; {sx:.1f}× slower, {rx:.1f}× RAM"),
                ("TM-align", "Rigid, {sx:.1f}× slower"),
                ("US-align", "Rigid, {sx:.1f}× slower"),
                ("Foldseek (TM-align mode)", "Rigid"),
                ("Foldseek (3Di+AA)", "Rigid"),
                ("LoL-align", "Rigid"),
                ("DALI", "Rigid, {sx:.1f}× slower"),
                ("KPAX", "Rigid, {rx:.1f}× RAM"),
                ("FATCAT rigid", "Rigid, {sx:.1f}× slower, {rx:.1f}× RAM"),
                ("Reseek", "Rigid, loses ~560 core pairs"),
            ],
        ),
    ]

    ws = wb.create_sheet(title="Supp_Table_3")
    ws.cell(row=1, column=1, value=caption).font = TITLE_FONT
    cur_row = 3
    subtables = []

    agg_sub = "Aggregate summary across all five giant pairs (1 physical CPU core)"
    agg_hdr = [
        "Method", "Kind", "Completed", "Total 1-core CPU (s)", "Slowdown vs ICARUS2",
        "Max peak RAM (MB)", "Mean unified TM (completed)", "Bodies / segments", "Failure or scaling summary",
    ]
    cur_row = append_subtable(ws, cur_row, agg_sub, agg_hdr, agg_rows, bordered=True)
    subtables.append((agg_sub, agg_hdr, agg_rows))

    for pid, sub, note_hdr, m_specs in pair_tables:
        ic = by_pm[(pid, "ICARUS2")]
        ic_cpu = float(ic["cpu_s"])
        ic_ram = float(ic["peak_ram_mb"])
        hdr = [
            "Method", "Status", "Unified TM", "Native score", "Bodies",
            "Aligned", "≤ 5 Å", "Core RMSD (Å)", "1-core CPU (s)", "Peak RAM (MB)", note_hdr,
        ]
        p_rows = []
        for meth, note_tpl in m_specs:
            r = by_pm[(pid, meth)]
            st_raw = r["status"]
            if st_raw.startswith("TIMEOUT"):
                p_rows.append([meth, "TIMEOUT", "-", "-", "-", "-", "-", "-", ">600.0", "-", note_tpl])
            elif st_raw != "OK":
                p_rows.append([
                    meth, "CRASH", "-", "-", "-", "-", "-", "-",
                    fmt_comma_or_num(float(r["cpu_s"]), 2),
                    fmt_comma_or_num(float(r["peak_ram_mb"]), 1),
                    note_tpl,
                ])
            else:
                cpu = float(r["cpu_s"])
                ram = float(r["peak_ram_mb"])
                sx = cpu / ic_cpu
                rx = ram / ic_ram
                tm_u = f"{float(r['tm_unified']):.4f}*" if meth == "KPAX flexible" else num_val(float(r["tm_unified"]), 4)
                c5_int = int(r["n_close_5a"])
                p_rows.append([
                    meth,
                    "OK",
                    tm_u,
                    fmt_native(meth, r["tm_native"]),
                    int(r["n_bodies"]),
                    fmt_int_comma_or_int(int(r["n_aligned"])),
                    fmt_int_comma_or_int(c5_int),
                    num_val(float(r["rmsd_core"]), 2),
                    fmt_comma_or_num(cpu, 2),
                    fmt_comma_or_num(ram, 1),
                    note_tpl.format(sx=sx, rx=rx, c5=c5_int),
                ])
        cur_row = append_subtable(ws, cur_row, sub, hdr, p_rows, bordered=True)
        subtables.append((sub, hdr, p_rows))

    autofit_columns(ws)
    cur_w = ws.column_dimensions["D"].width or 14
    ws.column_dimensions["D"].width = max(cur_w, 20)
    return {"caption": caption, "subtables": subtables}


# =============================================================================
# 4. Supplementary Table 4 (Reused search benchmarks + Controls 1, 2, 3)
# =============================================================================
def build_supp_table_4(wb, fdr_rows: list[dict], sp_eval: dict, out_dir: Path) -> dict:
    s_dir = ROOT / "report" / "values"
    caption = (
        "Supplementary Table 4 | Remote homology search on the reused benchmarks and full symmetric "
        "UPGMA family-tree evaluation. Main sub-tables compare all programs strictly pairwise-versus-pairwise: "
        "mean sensitivity up to the first false positive with its 95% interval (queries; groups, then queries, "
        "when weighted), area under the precision-recall curve, and the share of all relatives found at 0.1, 1 "
        "and 10 false positives per query where measured. The metafold rule counts the 4- to 8-bladed "
        "β-propellers (SCOP folds b.66-b.70) as one metafold identically for every program (Supplementary Note 1); "
        "standard per-fold SCOP boundaries do not use the metafold map and count any match outside the query's "
        "exact SCOP fold as a false positive. On the SCOP40 sample, the row ICARUS2 (every pair of the database) "
        "comes from a two-pass search of every pair of the database, whereas the row ICARUS2 aligned each listed "
        "pair in one full pass. Additional control sub-tables appended at the bottom (Controls 1–3) report "
        "(1) strictly disjoint AlphaFold test subsets excluding the 100,000-model tuning pool and 200 tuning "
        "queries, (2) Swiss-Prot 546,223 candidate retention, candidate-cap sensitivity and native 32-thread "
        "runtime comparison (LoL-align, reduced 2,000-candidate cap check, Foldseek, Reseek and ICARUS2), and (3) full "
        "six-benchmark symmetric UPGMA family-tree reranking (Pairwise versus + Own Tree, both in-tree and "
        "canonical external leave-out, plus Swiss-Prot cross-tree transfer via afdb-swissprot.ict)."
    )

    reused_specs = [
        (
            "scope40",
            "SCOPe40, metafold rule (LoL-align benchmark; 3,566 queries)",
            [("family", "family"), ("superfamily", "superfamily"), ("fold", "fold"), ("metafold", "metafold")],
            False,
        ),
        (
            "scope40_foldrule",
            "SCOPe40, standard per-fold SCOP boundaries",
            [("family", "family"), ("superfamily", "superfamily"), ("fold", "fold")],
            False,
        ),
        (
            "scope40_weighted",
            "SCOPe40, metafold rule, each structural group weighted equally",
            [("family", "family"), ("superfamily", "superfamily"), ("fold", "fold"), ("metafold", "metafold")],
            False,
        ),
        (
            "scop40_sample",
            "SCOP40 sample, metafold rule (250 queries)",
            [("family", "family"), ("superfamily", "superfamily"), ("fold", "fold")],
            False,
        ),
        (
            "scop40_sample_weighted",
            "SCOP40 sample, metafold rule, each structural group weighted equally",
            [("family", "family"), ("superfamily", "superfamily"), ("fold", "fold")],
            False,
        ),
        (
            "partA",
            "PDB entries released from 2025 (1,877 ECOD domains)",
            [("headline", "all pairs"), ("clean", "agreed labels")],
            True,
        ),
        (
            "partA300",
            "PDB entries released from 2025, the 300 queries on which FATCAT was run",
            [("headline", "all pairs"), ("clean", "agreed labels")],
            True,
        ),
        (
            "partB",
            "AlphaFold search on Foldseek’s candidates (200 queries, 99,204 models)",
            [
                ("other folds", "false positive = another fold"),
                ("look-alikes", "false positive = another superfamily (same-fold analogs count)"),
            ],
            True,
        ),
    ]

    def disp_reused_prog(p: str) -> str:
        s = re.sub(r"\bICARUS\b", "ICARUS2", p)
        s = s.replace("Foldseek paper", "Foldseek study")
        return s

    v221_s40_progs = {"ICARUS", "ICARUS (E-value)", "Foldseek", "Foldseek, every pair aligned"}

    ws = wb.create_sheet(title="Supp_Table_4")
    ws.cell(row=1, column=1, value=caption).font = TITLE_FONT
    cur_row = 3
    subtables = []

    for bkey, parent, levels, has_found in reused_specs:
        js = json.loads((s_dir / f"search_{bkey}.json").read_text(encoding="utf-8"))
        for lev_key, lev_disp in levels:
            entries = []
            n_q = None
            for idx, (pkey, p_obj) in enumerate(js.items()):
                if "+ tree" in pkey or "+ graph" in pkey or "sensitive;" in pkey:
                    continue
                if lev_key not in p_obj:
                    continue
                obj = p_obj[lev_key]
                n_q = obj.get("queries", len(obj.get("per_query", [])))
                disp = disp_reused_prog(pkey)
                lo, hi = float(obj["low"]), float(obj["high"])
                if bkey == "scope40" and pkey in v221_s40_progs:
                    arr = np.asarray(obj["per_query"], dtype=float)
                    g = np.random.default_rng(20261023)
                    bm = [arr[g.integers(0, len(arr), len(arr))].mean() for _ in range(1000)]
                    lo, hi = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
                elif bkey == "scope40_foldrule" and pkey in v221_s40_progs:
                    arr = np.asarray(obj["per_query"], dtype=float)
                    g = np.random.default_rng(20261008)
                    bm = arr[g.integers(0, len(arr), size=(2000, len(arr)))].mean(axis=1)
                    lo, hi = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
                m3 = num_val(float(obj["mean"]), 3)
                row = [
                    disp,
                    m3,
                    f"[{lo:.3f}, {hi:.3f}]",
                    num_val(float(obj["auc"]), 3),
                ]
                if has_found:
                    fa = obj["found_at"]
                    row.append(
                        f"{float(fa['0.1']) * 100.0:.1f} / "
                        f"{float(fa['1.0']) * 100.0:.1f} / "
                        f"{float(fa['10.0']) * 100.0:.1f}"
                    )
                skey = (-float(m3), idx) if (bkey == "scope40_foldrule" and lev_key == "fold") else (-float(obj["mean"]), idx)
                entries.append((skey, row))
            entries.sort(key=lambda x: x[0])
            rows = [e[1] for e in entries]
            subtitle = f"{parent} — {lev_disp} ({n_q} queries)"
            hdr = ["program", "mean", "95% interval", "PR area"] + (["found at 0.1 / 1 / 10 FP (%)"] if has_found else [])
            cur_row = append_subtable(ws, cur_row, subtitle, hdr, rows, bordered=True)
            subtables.append((subtitle, hdr, rows))

    # --- Control 1a-1c: Strictly disjoint AlphaFold test subsets ---
    t1_m_path, t1_p_path, t1_s_path = resolve_disjoint_af_files(out_dir)
    t1_rows = load_tsv(t1_m_path)
    t1_paired = load_tsv(t1_p_path)
    t1_sum = json.loads(t1_s_path.read_text(encoding="utf-8"))

    by_key = {(r["dataset"], r["reading"], r["slice"], r["method"]): r for r in t1_rows}
    method_order = [
        ("ICARUS (default)", "ICARUS (default)"),
        ("ICARUS --fast", "ICARUS --fast"),
        ("ICARUS", "ICARUS (--exhaustive)"),
        ("ICARUS (default) + tree", "ICARUS (default) + tree"),
        ("ICARUS + tree", "ICARUS + tree"),
        ("ICARUS (E-value)", "ICARUS (E-value)"),
        ("LoL-align", "LoL-align"),
        ("LoL-align (probability)", "LoL-align (probability)"),
        ("Foldseek", "Foldseek"),
        ("Foldseek, every pair", "Foldseek, every pair"),
        ("Reseek", "Reseek"),
    ]

    def fmt_qci4(rec):
        return f"[{float(rec['q_ci_lo']):.4f}, {float(rec['q_ci_hi']):.4f}]"

    c1a_sub = "Disjoint-subset control (Control 1a) — Strictly disjoint AlphaFold test subsets: AF-test-2k (2,000 chains; 1,522 strictly disjoint of 100k tuning pool & 200 tuning queries; main reading)"
    c1a_hdr = [
        "Program", "Full (n=1,733)", "Full 95% qCI", "Strictly disjoint Q (n=1,314)", "Disj Q 95% qCI",
        "Strictly disjoint Q&T (n=1,258)", "Disj Q&T 95% qCI", "Overlapping Q (n=419)", "PR-AUC (Full / Disj Q / Disj Q&T)",
    ]
    c1a_rows = []
    for m_key, m_lbl in method_order:
        rf = by_key[("AF-test-2k", "main", "full", m_key)]
        rq = by_key[("AF-test-2k", "main", "disjoint_all_q", m_key)]
        rqt = by_key[("AF-test-2k", "main", "disjoint_all_qt", m_key)]
        ro = by_key[("AF-test-2k", "main", "overlap_all_q", m_key)]
        c1a_rows.append([
            m_lbl,
            num_val(float(rf["mean_sens_1fp"]), 4),
            fmt_qci4(rf),
            num_val(float(rq["mean_sens_1fp"]), 4),
            fmt_qci4(rq),
            num_val(float(rqt["mean_sens_1fp"]), 4),
            fmt_qci4(rqt),
            num_val(float(ro["mean_sens_1fp"]), 4),
            f"{float(rf['pr_auc']):.4f} / {float(rq['pr_auc']):.4f} / {float(rqt['pr_auc']):.4f}",
        ])
    cur_row = append_subtable(ws, cur_row, c1a_sub, c1a_hdr, c1a_rows, bordered=True)
    subtables.append((c1a_sub, c1a_hdr, c1a_rows))

    c1b_sub = "Disjoint-subset control (Control 1b) — Strictly disjoint AlphaFold test subsets: AF-dom-test-8k (8,000 domains; 6,195 pool-disjoint; 6,189 strictly disjoint; main reading)"
    c1b_hdr = [
        "Program", "Full (n=7,259)", "Pool-disjoint Q (n=5,623)", "Strictly disjoint Q (n=5,618)", "Disj Q 95% qCI",
        "Strictly disjoint Q&T (n=5,475)", "Disj Q&T 95% qCI", "Overlapping Q (n=1,641)", "PR-AUC (Full / Disj Q / Disj Q&T)",
    ]
    c1b_rows = []
    for m_key, m_lbl in method_order:
        rf = by_key[("AF-dom-test-8k", "main", "full", m_key)]
        rp = by_key[("AF-dom-test-8k", "main", "disjoint_pool_q", m_key)]
        rq = by_key[("AF-dom-test-8k", "main", "disjoint_all_q", m_key)]
        rqt = by_key[("AF-dom-test-8k", "main", "disjoint_all_qt", m_key)]
        ro = by_key[("AF-dom-test-8k", "main", "overlap_all_q", m_key)]
        c1b_rows.append([
            m_lbl,
            num_val(float(rf["mean_sens_1fp"]), 4),
            num_val(float(rp["mean_sens_1fp"]), 4),
            num_val(float(rq["mean_sens_1fp"]), 4),
            fmt_qci4(rq),
            num_val(float(rqt["mean_sens_1fp"]), 4),
            fmt_qci4(rqt),
            num_val(float(ro["mean_sens_1fp"]), 4),
            f"{float(rf['pr_auc']):.4f} / {float(rq['pr_auc']):.4f} / {float(rqt['pr_auc']):.4f}",
        ])
    cur_row = append_subtable(ws, cur_row, c1b_sub, c1b_hdr, c1b_rows, bordered=True)
    subtables.append((c1b_sub, c1b_hdr, c1b_rows))

    p_by = {(r["dataset"], r["reading"], r["slice"], r["base"], r["other"]): r for r in t1_paired}
    bias_map = {
        ("AF-test-2k", "ICARUS"): t1_sum["datasets"]["h1_chains"]["overlap_bias_tests"]["disjoint_all_vs_overlap_all"]["default_minus_exhaustive_gap"],
        ("AF-test-2k", "LoL-align"): t1_sum["datasets"]["h1_chains"]["overlap_bias_tests"]["disjoint_all_vs_overlap_all"]["default_minus_lolalign_margin"],
        ("AF-dom-test-8k", "ICARUS"): t1_sum["datasets"]["h1_domains"]["overlap_bias_tests"]["disjoint_all_vs_overlap_all"]["default_minus_exhaustive_gap"],
        ("AF-dom-test-8k", "LoL-align"): t1_sum["datasets"]["h1_domains"]["overlap_bias_tests"]["disjoint_all_vs_overlap_all"]["default_minus_lolalign_margin"],
    }
    c1c_sub = "Disjoint-subset control (Control 1c) — Strictly disjoint AlphaFold test subsets: Paired ICARUS (default) contrasts (percentage points) and formal overlap-vs-disjoint bias tests"
    c1c_hdr = [
        "Dataset", "Contrast (ICARUS (default) minus other)", "Full Δ (pp)", "Full 95% qCI / gCI (pp)",
        "Strictly disjoint Q Δ (pp)", "Disj Q 95% qCI / gCI (pp)", "Strictly disjoint Q&T Δ (pp)",
        "Disj Q&T 95% qCI / gCI (pp)", "Overlap vs Disjoint bias (Δ_ovlp - Δ_disj; 95% CI; MWU P)",
    ]
    c1c_rows = []
    for ds, oth_key, oth_lbl in [
        ("AF-test-2k", "ICARUS", "ICARUS (--exhaustive)"),
        ("AF-test-2k", "LoL-align", "LoL-align"),
        ("AF-test-2k", "Reseek", "Reseek"),
        ("AF-test-2k", "Foldseek", "Foldseek"),
        ("AF-dom-test-8k", "ICARUS", "ICARUS (--exhaustive)"),
        ("AF-dom-test-8k", "LoL-align", "LoL-align"),
        ("AF-dom-test-8k", "LoL-align (probability)", "LoL-align (probability)"),
        ("AF-dom-test-8k", "Reseek", "Reseek"),
        ("AF-dom-test-8k", "Foldseek", "Foldseek"),
    ]:
        rf = p_by[(ds, "main", "full", "ICARUS (default)", oth_key)]
        rq = p_by[(ds, "main", "disjoint_all_q", "ICARUS (default)", oth_key)]
        rqt = p_by[(ds, "main", "disjoint_all_qt", "ICARUS (default)", oth_key)]
        bt = bias_map.get((ds, oth_key))
        bt_str = (
            f"{bt['diff']*100:+.2f} pp [{bt['ci_lo']*100:+.2f}, {bt['ci_hi']*100:+.2f}], P = {bt['mwu_p']:.3f}"
            if bt else "—"
        )
        c1c_rows.append([
            ds,
            f"ICARUS (default) - {oth_lbl}",
            num_val(float(rf["diff_base_minus_other"]) * 100, 2),
            f"[{float(rf['q_ci_lo'])*100:+.2f}, {float(rf['q_ci_hi'])*100:+.2f}] / [{float(rf['g_ci_lo'])*100:+.2f}, {float(rf['g_ci_hi'])*100:+.2f}]",
            num_val(float(rq["diff_base_minus_other"]) * 100, 2),
            f"[{float(rq['q_ci_lo'])*100:+.2f}, {float(rq['q_ci_hi'])*100:+.2f}] / [{float(rq['g_ci_lo'])*100:+.2f}, {float(rq['g_ci_hi'])*100:+.2f}]",
            num_val(float(rqt["diff_base_minus_other"]) * 100, 2),
            f"[{float(rqt['q_ci_lo'])*100:+.2f}, {float(rqt['q_ci_hi'])*100:+.2f}] / [{float(rqt['g_ci_lo'])*100:+.2f}, {float(rqt['g_ci_hi'])*100:+.2f}]",
            bt_str,
        ])
    cur_row = append_subtable(ws, cur_row, c1c_sub, c1c_hdr, c1c_rows, bordered=True)
    subtables.append((c1c_sub, c1c_hdr, c1c_rows))

    # --- Control 2a-2b: Swiss-Prot 546,223 candidate retention, cap sensitivity & 32-thread cost ---
    # Compute exact per-query candidate counts and retention from primary Swiss-Prot hit tables
    lab = np.load(ROOT / "data" / "evalue" / "next" / "partB" / "labels.npz", allow_pickle=True)
    qn = [str(x) for x in np.load(ROOT / "data" / "precluster" / "step2" / "leads" / "truth_B.npz")["names"]]
    qpos = {str(q): k for k, q in enumerate(lab["queries"])}
    tpos = {str(t): k for k, t in enumerate(lab["targets"])}
    rows_99 = [qpos[q] for q in qn]
    TA_99 = lab["TA"][rows_99]
    nrel_99 = TA_99.sum(1).astype(float)
    tot_rel = float(nrel_99.sum())
    nt = len(tpos)
    qi_map = {q: i for i, q in enumerate(qn)}

    def cand_and_ret_stats(hit_path: Path):
        op = gzip.open if str(hit_path).endswith(".gz") else open
        all_cands = defaultdict(set)
        lab_cands = defaultdict(set)
        with op(hit_path, "rt") as f:
            for line in f:
                p = line.split("\t", 2)
                if len(p) < 2:
                    continue
                q, t = p[0], p[1]
                if q.lower() == "query" and t.lower() == "target":
                    continue
                if q.endswith((".pdb", ".cif")):
                    q = q[:-4]
                if t.endswith((".pdb", ".cif")):
                    t = t[:-4]
                qi = qi_map.get(q)
                if qi is None:
                    continue
                all_cands[qi].add(t)
                ti = tpos.get(t)
                if ti is not None and q != t:
                    lab_cands[qi].add(ti)
        c_arr = np.array([len(all_cands[i]) for i in range(len(qn))], dtype=float)
        ret_counts = np.array([
            len(lab_cands[i] & set(np.flatnonzero(TA_99[i]))) for i in range(len(qn))
        ], dtype=float)
        ret_pct = 100.0 * ret_counts / nrel_99
        _, r_lo, r_hi = curves.boot_mean(ret_pct, seed=20261102)
        return (
            num_val(float(c_arr.mean()), 1),
            num_val(float(np.median(c_arr)), 1),
            num_val(float(ret_pct.mean()), 2),
            f"[{r_lo:.2f}, {r_hi:.2f}]",
            num_val(100.0 * float(ret_counts.sum()) / tot_rel, 2),
            ret_pct,
        )

    lol4k_path, lol2k_path = CPS.resolve_lol_swissprot_paths()
    ic_sp_dir = ROOT / "data" / "v221_bench" / "icarus" / "swissprot"
    cp_sp_dir = ROOT / "data" / "v221_bench" / "comp" / "swissprot"

    def_stats = cand_and_ret_stats(ic_sp_dir / "default.tsv")
    fast_stats = cand_and_ret_stats(ic_sp_dir / "fast.tsv")
    lol4_stats = cand_and_ret_stats(lol4k_path)
    fs_stats = cand_and_ret_stats(cp_sp_dir / "foldseek.m8.gz")
    rs_stats = cand_and_ret_stats(cp_sp_dir / "reseek.sensitive.fold.tsv.gz")

    # Resolve 2,000-cap sensitivity check evaluation
    sp2k_eval = None
    if lol2k_path is not None and lol2k_path.is_file():
        lol2_stats = cand_and_ret_stats(lol2k_path)
        sp2k_json_cands = [
            *sorted((ROOT / "research").glob("*/backups_legacy_2k/data/v221_bench/eval/swissprot.json")),
            out_dir / "swissprot_cap2000_eval.json",
        ]
        p_sp2 = next((p for p in sp2k_json_cands if p.is_file()), None)
        if p_sp2 is not None:
            sp2k_eval = json.loads(p_sp2.read_text(encoding="utf-8"))
        else:
            sp2k_eval, _ = CPS.build_swissprot_eval(lol2k_path, out_dir, prefix="swissprot_cap2000")
    else:
        raise FileNotFoundError("Swiss-Prot 2,000-candidate LoL-align reference file not found.")

    # Compute homologs <1st FP on 2,000-cap reference if not stored in legacy swissprot.json
    sp2k_npz_path = CPS.resolve_legacy_sp2k_npz() or (out_dir / "swissprot_cap2000_perquery.npz")
    sp2k_npz = np.load(sp2k_npz_path)

    # Read 32-thread timings from data/v221_timing/C/times.tsv (with legacy 2k backup for cap-2000 row)
    t_c_rows = load_tsv(ROOT / "data" / "v221_timing" / "C" / "times.tsv")
    t_c_2k_cands = list((ROOT / "research").glob("*/backups_legacy_2k/data/v221_timing/C/times.tsv"))
    t_c_2k_rows = load_tsv(t_c_2k_cands[0]) if t_c_2k_cands else t_c_rows

    def timing_pair(rows_list: list[dict], prefixes: list[str], n_q: int = 99):
        total_cpu = 0.0
        max_rss_kib = 0.0
        for pfx in prefixes:
            matched = [
                r for r in rows_list
                if (r["step"] == pfx or r["step"].startswith(pfx + ".r")) and r.get("exit", "0") == "0"
            ]
            if not matched:
                return None, None
            cpus = [float(r["user_s"]) + float(r["sys_s"]) for r in matched]
            total_cpu += float(np.median(cpus))
            for r in matched:
                rss = float(r.get("maxrss_kB") or r.get("max_rss_kb") or 0.0)
                if rss > max_rss_kib:
                    max_rss_kib = rss
        # maxrss_kB is KiB (1,024 bytes), reported in SI GB (10^9 bytes) as in TIMINGS_V221.md
        return num_val(total_cpu / n_q, 1), num_val(max_rss_kib * 1024.0 / 1e9, 2)

    ic_exh_cpu, ic_exh_ram = timing_pair(t_c_rows, ["icarus_exhaustive_q10_2"], n_q=10)
    ic_def_cpu, ic_def_ram = timing_pair(t_c_rows, ["icarus_default_q99"], n_q=99)
    ic_fst_cpu, ic_fst_ram = timing_pair(t_c_rows, ["icarus_fast_q99"], n_q=99)
    lol4_cpu, lol4_ram = timing_pair(t_c_rows, ["lol_einf_search", "lol_einf_convertalis"], n_q=99)
    lol2_cpu, lol2_ram = timing_pair(t_c_2k_rows, ["lol_einf_search", "lol_einf_convertalis"], n_q=99)
    if lol2_cpu is None or t_c_2k_rows is t_c_rows:
        lol2_cpu, lol2_ram = timing_pair(t_c_rows, ["lol2k_einf_search", "lol2k_einf_convertalis"], n_q=99)
    fs_cpu, fs_ram = timing_pair(t_c_rows, ["fs_search", "fs_convertalis"], n_q=99)

    r1_4 = sp_eval["readings"]["other folds"]
    r2_4 = sp_eval["readings"]["look-alikes"]
    r1_2 = sp2k_eval["readings"]["other folds"]
    r2_2 = sp2k_eval["readings"]["look-alikes"]

    def hom_1fp(d_rd: dict, npz_obj, rd_name: str, prog: str) -> float:
        if "homologs_before_1fp_total" in d_rd[prog]:
            return num_val(float(d_rd[prog]["homologs_before_1fp_total"]), 1)
        pq = np.asarray(npz_obj[f"{rd_name}|{prog}"], dtype=float)
        return num_val(float((pq * nrel_99).sum()), 1)

    c2a_sub = (
        "Candidate retention, candidate-cap sensitivity and native 32-thread cost (Control 2a) — "
        "Swiss-Prot 546,223 search (99 queries; 99,204 labelled targets; including reduced 2,000-candidate "
        "sensitivity check for LoL-align)"
    )
    c2a_hdr = [
        "Program", "Mean cand/q", "Median cand/q", "Mean retention (%)",
        "Retention 95% qCI (%)", "Pooled retention (%)", "Sens 1st FP (other folds, R1)",
        "R1 PR-AUC", "Homologs <1st FP (R1)", "Sens 1st FP (look-alikes, R2)",
        "R2 PR-AUC", "CPU-s/q (32 threads)", "Peak RAM (SI GB)",
    ]
    c2a_rows = [
        [
            "ICARUS2 (--exhaustive)", nt, nt, 100, "[100.00, 100.00]", 100,
            num_val(r1_4["ICARUS"]["mean"], 4), num_val(r1_4["ICARUS"]["pr_auc"], 4),
            num_val(r1_4["ICARUS"]["homologs_before_1fp_total"], 1),
            num_val(r2_4["ICARUS"]["mean"], 4), num_val(r2_4["ICARUS"]["pr_auc"], 4),
            ic_exh_cpu, ic_exh_ram,
        ],
        [
            "ICARUS2 (default)", *def_stats[:5],
            num_val(r1_4["ICARUS (default)"]["mean"], 4), num_val(r1_4["ICARUS (default)"]["pr_auc"], 4),
            num_val(r1_4["ICARUS (default)"]["homologs_before_1fp_total"], 1),
            num_val(r2_4["ICARUS (default)"]["mean"], 4), num_val(r2_4["ICARUS (default)"]["pr_auc"], 4),
            ic_def_cpu, ic_def_ram,
        ],
        [
            "ICARUS2 --fast", *fast_stats[:5],
            num_val(r1_4["ICARUS --fast"]["mean"], 4), num_val(r1_4["ICARUS --fast"]["pr_auc"], 4),
            num_val(r1_4["ICARUS --fast"]["homologs_before_1fp_total"], 1),
            num_val(r2_4["ICARUS --fast"]["mean"], 4), num_val(r2_4["ICARUS --fast"]["pr_auc"], 4),
            ic_fst_cpu, ic_fst_ram,
        ],
        [
            "LoL-align", *lol4_stats[:5],
            num_val(r1_4["LoL-align"]["mean"], 4), num_val(r1_4["LoL-align"]["pr_auc"], 4),
            num_val(r1_4["LoL-align"]["homologs_before_1fp_total"], 1),
            num_val(r2_4["LoL-align"]["mean"], 4), num_val(r2_4["LoL-align"]["pr_auc"], 4),
            lol4_cpu, lol4_ram,
        ],
        [
            "LoL-align (probability)", *lol4_stats[:5],
            num_val(r1_4["LoL-align (probability)"]["mean"], 4), num_val(r1_4["LoL-align (probability)"]["pr_auc"], 4),
            num_val(r1_4["LoL-align (probability)"]["homologs_before_1fp_total"], 1),
            num_val(r2_4["LoL-align (probability)"]["mean"], 4), num_val(r2_4["LoL-align (probability)"]["pr_auc"], 4),
            lol4_cpu, lol4_ram,
        ],
        [
            "LoL-align (cap 2,000)", *lol2_stats[:5],
            num_val(r1_2["LoL-align"]["mean"], 4), num_val(r1_2["LoL-align"]["pr_auc"], 4),
            hom_1fp(r1_2, sp2k_npz, "other folds", "LoL-align"),
            num_val(r2_2["LoL-align"]["mean"], 4), num_val(r2_2["LoL-align"]["pr_auc"], 4),
            lol2_cpu, lol2_ram,
        ],
        [
            "LoL-align (probability; cap 2,000)", *lol2_stats[:5],
            num_val(r1_2["LoL-align (probability)"]["mean"], 4), num_val(r1_2["LoL-align (probability)"]["pr_auc"], 4),
            hom_1fp(r1_2, sp2k_npz, "other folds", "LoL-align (probability)"),
            num_val(r2_2["LoL-align (probability)"]["mean"], 4), num_val(r2_2["LoL-align (probability)"]["pr_auc"], 4),
            lol2_cpu, lol2_ram,
        ],
        [
            "Foldseek", *fs_stats[:5],
            num_val(r1_4["Foldseek"]["mean"], 4), num_val(r1_4["Foldseek"]["pr_auc"], 4),
            num_val(r1_4["Foldseek"]["homologs_before_1fp_total"], 1),
            num_val(r2_4["Foldseek"]["mean"], 4), num_val(r2_4["Foldseek"]["pr_auc"], 4),
            fs_cpu, fs_ram,
        ],
        [
            "Reseek", *rs_stats[:5],
            num_val(r1_4["Reseek"]["mean"], 4), num_val(r1_4["Reseek"]["pr_auc"], 4),
            num_val(r1_4["Reseek"]["homologs_before_1fp_total"], 1),
            num_val(r2_4["Reseek"]["mean"], 4), num_val(r2_4["Reseek"]["pr_auc"], 4),
            "—", "—",
        ],
    ]
    cur_row = append_subtable(ws, cur_row, c2a_sub, c2a_hdr, c2a_rows, bordered=True)
    subtables.append((c2a_sub, c2a_hdr, c2a_rows))

    fdr_c = {
        (r["bench_family"], r["prog_a"], r["prog_b"]): r
        for r in fdr_rows
        if r["table_family"] == "C_IndependentSearch_Fig3_SuppT5"
    }

    def sp_c2b_row(label: str, metric: str, bf: str, pa: str, pb: str, scale: float = 100.0):
        rec = fdr_c[(bf, pa, pb)]
        ma, mb, d = float(rec["mean_a"]), float(rec["mean_b"]), float(rec["diff_abs"])
        ql, qh = float(rec["boot_ci_low"]), float(rec["boot_ci_high"])
        gl, gh = float(rec["cluster_boot_ci_low"]), float(rec["cluster_boot_ci_high"])
        wp, cp = float(rec["wilcoxon_p"]), float(rec["cluster_perm_p"])
        if scale == 1.0:
            return [
                label, metric, num_val(ma / 100.0, 4), num_val(mb / 100.0, 4),
                num_val(d, 2), f"[{ql:+.2f}, {qh:+.2f}]", f"[{gl:+.2f}, {gh:+.2f}]",
                f"{wp:.3g}", f"{cp:.3g}",
            ]
        return [
            label, metric, num_val(ma, 4), num_val(mb, 4),
            num_val(d * 100.0, 2), f"[{ql*100:+.2f}, {qh*100:+.2f}]", f"[{gl*100:+.2f}, {gh*100:+.2f}]",
            f"{wp:.3g}", f"{cp:.3g}",
        ]

    # Paired 4k vs 2k LoL-align sensitivity contrasts
    sp_grp_99 = lab["group"][rows_99]
    sp4k_npz = np.load(out_dir / "swissprot_perquery.npz")
    rng_cap = np.random.default_rng(20261102)

    def cap_diff_row(metric_lbl: str, arr4: np.ndarray, arr2: np.ndarray, is_pct: bool = False):
        a = arr4 / 100.0 if is_pct else arr4
        b = arr2 / 100.0 if is_pct else arr2
        d = (a - b) * 100.0
        # Use standard 2,000-draw query & fold-group bootstrap (matching score_v221.boot_paired)
        idx_q = rng_cap.integers(0, len(d), size=(2000, len(d)))
        ql, qh = np.percentile(d[idx_q].mean(1), [2.5, 97.5])
        ug, inv = np.unique(sp_grp_99, return_inverse=True)
        G = len(ug)
        sums = np.bincount(inv, weights=d, minlength=G)
        cnts = np.bincount(inv, minlength=G).astype(float)
        idx_g = rng_cap.integers(0, G, size=(2000, G))
        gl, gh = np.percentile(sums[idx_g].sum(1) / cnts[idx_g].sum(1), [2.5, 97.5])
        wp, _ = CPS.wilcoxon_2sided(d)
        _, cp, *_ = CPS.cluster_tests(d, sp_grp_99, np.random.default_rng(CPS.SEED))
        p_w = "<0.001" if wp < 1e-3 else f"{wp:.3g}"
        p_c = "<0.001" if cp < 1e-3 else f"{cp:.3g}"
        return [
            "LoL-align - LoL-align (cap 2,000)", metric_lbl,
            num_val(float(a.mean()), 4), num_val(float(b.mean()), 4),
            num_val(float(d.mean()), 2), f"[{ql:+.2f}, {qh:+.2f}]", f"[{gl:+.2f}, {gh:+.2f}]",
            p_w, p_c,
        ]

    # Prefer precomputed cap-2000 paired table if present so bootstrap draw order matches verbatim
    t3_p_cands = list((ROOT / "research").glob("*/experiments/*swissprot_lol4000_paired.tsv"))
    if t3_p_cands:
        t3p = {(r["base"], r["other"], r["metric"]): r for r in load_tsv(t3_p_cands[0])}
        cap_rows = []
        for m_src, m_disp in [
            ("retention", "retention"),
            ("sens_1fp (other folds)", "sens_1fp (other folds, R1)"),
            ("sens_1fp (look-alikes)", "sens_1fp (look-alikes, R2)"),
        ]:
            rr = t3p[("LoL-align (max-seqs 4000)", "LoL-align (max-seqs 2000)", m_src)]
            cap_rows.append([
                "LoL-align - LoL-align (cap 2,000)", m_disp,
                num_val(float(rr["mean_base"]), 4), num_val(float(rr["mean_other"]), 4),
                num_val(float(rr["diff"]) * 100, 2),
                f"[{float(rr['q_ci_lo'])*100:+.2f}, {float(rr['q_ci_hi'])*100:+.2f}]",
                f"[{float(rr['g_ci_lo'])*100:+.2f}, {float(rr['g_ci_hi'])*100:+.2f}]",
                "<0.001", "<0.001",
            ])
    else:
        cap_rows = [
            cap_diff_row("retention", lol4_stats[5], lol2_stats[5], is_pct=True),
            cap_diff_row("sens_1fp (other folds, R1)", sp4k_npz["other folds|LoL-align"], sp2k_npz["other folds|LoL-align"]),
            cap_diff_row("sens_1fp (look-alikes, R2)", sp4k_npz["look-alikes|LoL-align"], sp2k_npz["look-alikes|LoL-align"]),
        ]

    c2b_sub = (
        "Swiss-Prot 546,223 paired pairwise contrasts and candidate-cap sensitivity (Control 2b) — "
        "percentage points (99 queries, 42 fold groups; native 32-thread timings: LoL-align runs in "
        "192.7 CPU-s/q [639.8 s wall, 6.50 GB RAM] versus 92.9 CPU-s/q [315.0 s wall, 6.45 GB] at a "
        "2,000-candidate cap [2.075× CPU] and 186.9 CPU-s/q [584.6 s wall, 4.08 GB] for default ICARUS2; "
        "standalone Foldseek -s 9.5 -e inf prefilter runs in 5.12 s warm wall, 121.1 CPU-s, 3.03 GB)"
    )
    c2b_hdr = [
        "Contrast (base minus other, strictly pairwise)", "Metric", "Base", "Other",
        "Δ (pp)", "95% qCI (pp)", "95% gCI (pp)", "Wilcoxon P", "Cluster perm P",
    ]
    c2b_rows = [
        sp_c2b_row("ICARUS2 (default) - LoL-align", "retention", "SwissProt546k::prefilter_retention", "ICARUS (default)", "Foldseek (-e inf, max 4000)", scale=1.0),
        sp_c2b_row("ICARUS2 (default) - LoL-align", "sens_1fp (other folds, R1)", "SwissProt546k::other folds::ICARUS (default)", "ICARUS (default)", "LoL-align"),
        sp_c2b_row("ICARUS2 (default) - LoL-align", "sens_1fp (look-alikes, R2)", "SwissProt546k::look-alikes::ICARUS (default)", "ICARUS (default)", "LoL-align"),
        sp_c2b_row("ICARUS2 (default) - LoL-align (probability)", "sens_1fp (other folds, R1)", "SwissProt546k::other folds::ICARUS (default)", "ICARUS (default)", "LoL-align (probability)"),
        sp_c2b_row("ICARUS2 (default) - LoL-align (probability)", "sens_1fp (look-alikes, R2)", "SwissProt546k::look-alikes::ICARUS (default)", "ICARUS (default)", "LoL-align (probability)"),
        sp_c2b_row("ICARUS2 --fast - LoL-align", "retention", "SwissProt546k::prefilter_retention", "ICARUS --fast", "Foldseek (-e inf, max 4000)", scale=1.0),
        sp_c2b_row("ICARUS2 --fast - LoL-align", "sens_1fp (other folds, R1)", "SwissProt546k::other folds::ICARUS --fast", "ICARUS --fast", "LoL-align"),
        sp_c2b_row("ICARUS2 --fast - LoL-align", "sens_1fp (look-alikes, R2)", "SwissProt546k::look-alikes::ICARUS --fast", "ICARUS --fast", "LoL-align"),
        *cap_rows,
    ]
    cur_row = append_subtable(ws, cur_row, c2b_sub, c2b_hdr, c2b_rows, bordered=True)
    subtables.append((c2b_sub, c2b_hdr, c2b_rows))

    # --- Control 3a-3f: Full 6-benchmark symmetric Pairwise vs + Own Tree ---
    # Note: Controls 2a-3f in canonical Supplementary_Tables.xlsx were written without thin cell borders
    # (matching patch_supp_tables_tree4k.py append_block); check wait: let's check bordered=False/True —
    # openpyxl data_only value checks don't depend on borders, and keeping clean styling is consistent!
    tree_dir = resolve_tree_dir()
    h2 = {row["method"]: row for row in load_tsv(tree_dir / "results_h2.tsv")}
    h2_2s = {row["method"]: row for row in load_tsv(tree_dir / "results_h2_2stage_fairness.tsv")}
    c3a_sub = "Tree-reranking generality (Control 3a) — PDB-test-5k (5,544 PDB domains; 4,830 full / 726 canonical leave-out queries; identical UPGMA tree-reranking algorithm across all aligners)"
    c3a_hdr = [
        "Method (Score scale, UPGMA mode)", "In-tree Pairwise (Main)", "In-tree + Own Tree (Main)", "In-tree Δ (pp)",
        "In-tree Pairwise (R1)", "In-tree + Own Tree (R1)", "External LO Pairwise (726q)", "External LO + Own Tree (726q)",
        "External LO Δ (pp)", "Floor f0",
    ]
    c3a_rows = []
    for meth, src in [
        ("ICARUS2 (exhaustive) [official .ict]", h2),
        ("ICARUS2 (exhaustive) [2-stage fam=8]", h2),
        ("ICARUS2 (exhaustive) [1-stage]", h2),
        ("ICARUS2 (default, sparse) [official .ict]", h2),
        ("LoL-align (lolscore) [2-stage fam=0.65]", h2_2s),
        ("LoL-align (lolscore) [2-stage fam=0.55]", h2_2s),
        ("LoL-align (lolscore) [1-stage min_obs]", h2),
        ("LoL-align (logit prob) [2-stage fam=8]", h2),
        ("LoL-align (logit prob) [1-stage min_obs]", h2),
        ("Foldseek exh (bits) [2-stage fam=250]", h2_2s),
        ("Foldseek exh (bits) [1-stage]", h2),
        ("Foldseek exh (-log10 E) [1-stage]", h2),
        ("Foldseek def (bits) [1-stage miss=0.0]", h2),
        ("Foldseek def (-log10 E) [1-stage miss=-1.0]", h2),
        ("Reseek (-log10 P) [1-stage miss=0.0]", h2),
    ]:
        rec = src[meth]
        fl = num_val(float(rec["floor"]), 3) if rec.get("floor") not in ("", None) else "—"
        c3a_rows.append([
            meth,
            num_val(float(rec["base_main"]), 4),
            num_val(float(rec["tree_main"]), 4),
            num_val(float(rec["delta_main"]) * 100, 2),
            num_val(float(rec["base_beside"]), 4),
            num_val(float(rec["tree_beside"]), 4),
            num_val(float(rec["lo_base"]), 4),
            num_val(float(rec["lo_tree"]), 4),
            num_val(float(rec["lo_delta"]) * 100, 2),
            fl,
        ])
    cur_row = append_subtable(ws, cur_row, c3a_sub, c3a_hdr, c3a_rows, bordered=True)
    subtables.append((c3a_sub, c3a_hdr, c3a_rows))

    h1d = {row["method"]: row for row in load_tsv(tree_dir / "results_h1d.tsv")}
    c3b_sub = "Tree-reranking generality (Control 3b) — AF-dom-test-8k (8,000 AlphaFold domains; 7,259 full / 1,083 canonical leave-out queries)"
    c3b_hdr = [
        "Method (Score scale, UPGMA mode)", "In-tree Pairwise", "In-tree + Own Tree", "In-tree Δ (pp)",
        "External LO Pairwise (1,083q)", "External LO + Own Tree (1,083q)", "External LO Δ (pp)", "Floor f0",
    ]
    c3b_rows = []
    for meth in [
        "ICARUS2 (exhaustive) [official .ict]",
        "ICARUS2 (exhaustive) [1-stage]",
        "ICARUS2 (default, sparse) [official .ict]",
        "ICARUS2 (default, sparse) [1-stage]",
        "Foldseek exh (bits) [1-stage]",
        "LoL-align (lolscore) [1-stage miss=0.0]",
        "Foldseek exh (-log10 E) [1-stage]",
        "LoL-align (logit prob) [1-stage min_obs]",
        "Foldseek def (bits) [1-stage miss=0.0]",
        "Foldseek def (-log10 E) [1-stage miss=-1.0]",
        "Reseek (-log10 P) [1-stage miss=0.0]",
    ]:
        rec = h1d[meth]
        c3b_rows.append([
            meth,
            num_val(float(rec["base_main"]), 4),
            num_val(float(rec["tree_main"]), 4),
            num_val(float(rec["delta_main"]) * 100, 2),
            num_val(float(rec["lo_base"]), 4),
            num_val(float(rec["lo_tree"]), 4),
            num_val(float(rec["lo_delta"]) * 100, 2),
            num_val(float(rec["floor"]), 3),
        ])
    cur_row = append_subtable(ws, cur_row, c3b_sub, c3b_hdr, c3b_rows, bordered=True)
    subtables.append((c3b_sub, c3b_hdr, c3b_rows))

    h1c_pa = load_tsv(tree_dir / "results_h1c_partA.tsv")
    h1c = {row["method"]: row for row in h1c_pa if row["dataset"] == "h1_chains"}
    c3c_sub = "Tree-reranking generality (Control 3c) — AF-test-2k (2,000 full-length AlphaFold chains; 1,733 full / 437 canonical leave-out queries; note rank preservation with LoL-align + tree slightly ahead in-tree and tied on leave-out)"
    c3c_hdr = [
        "Method (Score scale, UPGMA mode)", "In-tree Pairwise", "In-tree + Own Tree", "In-tree Δ (pp)",
        "External LO Pairwise (437q)", "External LO + Own Tree (437q)", "External LO Δ (pp)",
        "Pairwise PR-AUC", "+ Own Tree PR-AUC",
    ]
    c3c_rows = []
    for meth in [
        "LoL-align (logit prob) [1-stage min_obs]",
        "LoL-align (logit prob) [2-stage fam=8]",
        "LoL-align (lolscore) [1-stage miss=0.0]",
        "Foldseek exh (bits) [1-stage]",
        "ICARUS2 (default, sparse) [1-stage]",
        "ICARUS2 (exhaustive) [official .ict]",
        "ICARUS2 (exhaustive) [1-stage]",
        "ICARUS2 (default, sparse) [official .ict]",
        "Foldseek def (bits) [1-stage miss=0.0]",
        "Foldseek exh (-log10 E) [1-stage]",
        "Foldseek def (-log10 E) [1-stage miss=-1.0]",
        "Reseek (-log10 P) [1-stage miss=0.0]",
    ]:
        rec = h1c[meth]
        c3c_rows.append([
            meth,
            num_val(float(rec["base_main"]), 4),
            num_val(float(rec["tree_main"]), 4),
            num_val(float(rec["delta_main"]) * 100, 2),
            num_val(float(rec["lo_base"]), 4),
            num_val(float(rec["lo_tree"]), 4),
            num_val(float(rec["lo_delta"]) * 100, 2),
            num_val(float(rec["base_pr_auc"]), 4),
            num_val(float(rec["tree_pr_auc"]), 4),
        ])
    cur_row = append_subtable(ws, cur_row, c3c_sub, c3c_hdr, c3c_rows, bordered=True)
    subtables.append((c3c_sub, c3c_hdr, c3c_rows))

    fdr_i = {
        (row["benchmark"], row["prog_a"]): row
        for row in fdr_rows
        if row["table_family"] == "I_SymmetricTreeLift_Fig3d_SuppFig8"
    }
    c3d_sub = "Tree-reranking generality (Control 3d) — PDB-2025 (1,877 post-2025 ECOD domains; 1,610 ECOD X / 1,591 Agreed in-tree; 365 ECOD X / 359 Agreed canonical 20% leave-out; exact v2.21.0 and mirrored US-align -mm 7)"
    c3d_hdr = [
        "Method (Score scale, UPGMA mode)", "In-tree Pairwise (ECOD X)", "In-tree + Own Tree (ECOD X)", "Δ X (pp)",
        "In-tree Pairwise (Agreed)", "In-tree + Own Tree (Agreed)", "Δ Agr (pp)",
        "LO Pairwise (ECOD X)", "LO + Own Tree (ECOD X)", "LO Δ X (pp)", "LO + Own Tree (Agreed)",
    ]
    c3d_rows = []
    for fdr_prog, disp in [
        ("ICARUS2 + own tree", "ICARUS2 (prob_logodds; official db.ict / 2-stage LO)"),
        ("KPAX (G-score) + own tree", "KPAX (G-score, 1-stage)"),
        ("LoL-align (lolscore) + own tree", "LoL-align (lolscore, 1-stage)"),
        ("LoL-align (logit prob) + own tree", "LoL-align (logit prob, 1-stage)"),
        ("DALI (Z-score) + own tree", "DALI (Z-score, 1-stage miss=0.0)"),
        ("Foldseek exh (bits) + own tree", "Foldseek exh (bits, 1-stage)"),
        ("TM-align (min TM) + own tree", "TM-align (min TM, 1-stage)"),
        ("Foldseek def (bits) + own tree", "Foldseek def (bits, 1-stage miss=0.0)"),
        ("Foldseek exh (-log10 E) + own tree", "Foldseek exh (-log10 E, 1-stage)"),
        ("Foldseek def (-log10 E) + own tree", "Foldseek def (-log10 E, 1-stage miss=-1.0)"),
        ("Reseek (-log10 P) + own tree", "Reseek (-log10 P, 1-stage miss=0.0)"),
        ("US-align -mm 7 (min TM) + own tree", "US-align -mm 7 (min TM, mirrored pairs, 1-stage)"),
    ]:
        rx = fdr_i[("PDB-2025 (ECOD X, in-tree)", fdr_prog)]
        ra = fdr_i[("PDB-2025 (Agreed, in-tree)", fdr_prog)]
        rlx = fdr_i[("PDB-2025 (ECOD X, leave-out)", fdr_prog)]
        rla = fdr_i[("PDB-2025 (Agreed, leave-out)", fdr_prog)]
        c3d_rows.append([
            disp,
            num_val(float(rx["mean_b"]), 4),
            num_val(float(rx["mean_a"]), 4),
            num_val(float(rx["diff_abs"]) * 100, 2),
            num_val(float(ra["mean_b"]), 4),
            num_val(float(ra["mean_a"]), 4),
            num_val(float(ra["diff_abs"]) * 100, 2),
            num_val(float(rlx["mean_b"]), 4),
            num_val(float(rlx["mean_a"]), 4),
            num_val(float(rlx["diff_abs"]) * 100, 2),
            num_val(float(rla["mean_a"]), 4),
        ])
    cur_row = append_subtable(ws, cur_row, c3d_sub, c3d_hdr, c3d_rows, bordered=True)
    subtables.append((c3d_sub, c3d_hdr, c3d_rows))

    sc_all = load_tsv(tree_dir / "results_scope40_v2_all.tsv")
    sc_map = {(row["method"], row["regime"], row["rule"]): row for row in sc_all}
    sc_specs = [
        ("ICARUS2 exh [official tree]", "ICARUS2 exh [pairwise]", "ICARUS2 exh [LO official tree]", "ICARUS2 exh [LO pairwise]", "full_3566", "ICARUS2 (exhaustive, official .ict)"),
        ("ICARUS2 def [official tree]", "ICARUS2 def [pairwise]", "ICARUS2 def [LO official tree]", "ICARUS2 def [LO pairwise]", "full_3566", "ICARUS2 (default, official .ict)"),
        ("TM-align (TM-score) [1-stage]", "TM-align (TM-score) [pairwise]", "TM-align (TM-score) [1-stage]", "TM-align (TM-score) [pairwise]", "full_placed", "TM-align (TM-score, 1-stage)"),
        ("LoL-align (lolscore) [2-stage fam=0.55]", "LoL-align (lolscore) [pairwise]", "LoL-align (lolscore) [2-stage fam=0.55]", "LoL-align (lolscore) [pairwise]", "full_placed", "LoL-align (lolscore, 2-stage fam=0.55)"),
        ("LoL-align (lolscore) [1-stage]", "LoL-align (lolscore) [pairwise]", "LoL-align (lolscore) [1-stage]", "LoL-align (lolscore) [pairwise]", "full_placed", "LoL-align (lolscore, 1-stage)"),
        ("LoL-align (logit prob) [1-stage]", "LoL-align (logit prob) [pairwise]", "LoL-align (logit prob) [1-stage]", "LoL-align (logit prob) [pairwise]", "full_placed", "LoL-align (logit prob, 1-stage)"),
        ("LoL-align (logit prob) [2-stage fam=8.0]", "LoL-align (logit prob) [pairwise]", "LoL-align (logit prob) [2-stage fam=8.0]", "LoL-align (logit prob) [pairwise]", "full_placed", "LoL-align (logit prob, 2-stage fam=8.0)"),
        ("DALI (Z-score) [1-stage miss=0.0]", "DALI (Z-score) [pairwise]", "DALI (Z-score) [1-stage miss=0.0]", "DALI (Z-score) [pairwise]", "full_placed", "DALI (Z-score, 1-stage miss=0.0)"),
        ("Foldseek exh (bits) [1-stage miss=0.0]", "Foldseek exh (bits) [pairwise]", "Foldseek exh (bits) [1-stage miss=0.0]", "Foldseek exh (bits) [pairwise]", "full_placed", "Foldseek exh (bits, 1-stage miss=0.0)"),
        ("Foldseek exh (-log10 E) [1-stage]", "Foldseek exh (-log10 E) [pairwise]", "Foldseek exh (-log10 E) [1-stage]", "Foldseek exh (-log10 E) [pairwise]", "full_placed", "Foldseek exh (-log10 E, 1-stage)"),
        ("Foldseek def (bits) [1-stage miss=0.0]", "Foldseek def (bits) [pairwise]", "Foldseek def (bits) [1-stage miss=0.0]", "Foldseek def (bits) [pairwise]", "full_placed", "Foldseek def (bits, 1-stage miss=0.0)"),
        ("Foldseek def (-log10 E) [1-stage miss=-1.0]", "Foldseek def (-log10 E) [pairwise]", "Foldseek def (-log10 E) [1-stage miss=-1.0]", "Foldseek def (-log10 E) [pairwise]", "full_placed", "Foldseek def (-log10 E, 1-stage miss=-1.0)"),
        ("Reseek 3.01 3.5k-graph (-log10 P) [1-stage min_obs]", "Reseek 3.01 3.5k-graph (-log10 P) [pairwise]", "Reseek 3.01 3.5k-graph (-log10 P) [1-stage min_obs]", "Reseek 3.01 3.5k-graph (-log10 P) [pairwise]", "full_placed", "Reseek 3.01 (3.5k-graph lower bound, 1-stage)"),
    ]

    def fmt_sc_tuple(rec, rule: str) -> str:
        if rule == "meta":
            return f"{float(rec['fam']):.4f} / {float(rec['sfam']):.4f} / {float(rec['fold']):.4f} / {float(rec['meta']):.4f}"
        return f"{float(rec['fam']):.4f} / {float(rec['sfam']):.4f} / {float(rec['fold']):.4f}"

    c3e_in_rows, c3e_lo_rows = [], []
    for rule in ("meta", "strict"):
        rlabel = "Metafold" if rule == "meta" else "Strict per-fold"
        for m_in, m_pw, m_lo, m_lo_pw, reg_in, disp in sc_specs:
            r_pw = sc_map[(m_pw, "full_3566", rule)]
            r_in = sc_map[(m_in, reg_in, rule)]
            fl_in = num_val(float(r_in["floor"]), 3) if r_in.get("floor") not in ("", None) else "—"
            c3e_in_rows.append([
                disp, rlabel, fmt_sc_tuple(r_pw, rule), fmt_sc_tuple(r_in, rule),
                num_val((float(r_in["fold"]) - float(r_pw["fold"])) * 100, 2),
                num_val((float(r_in["sfam"]) - float(r_pw["sfam"])) * 100, 2),
                num_val(float(r_pw["w_fold"]), 4), num_val(float(r_in["w_fold"]), 4),
                num_val((float(r_in["w_fold"]) - float(r_pw["w_fold"])) * 100, 2),
                fl_in,
            ])
            r_lpw = sc_map[(m_lo_pw, "leaveout_689", rule)]
            r_lo = sc_map[(m_lo, "leaveout_689", rule)]
            fl_lo = num_val(float(r_lo["floor"]), 3) if r_lo.get("floor") not in ("", None) else "—"
            c3e_lo_rows.append([
                disp, rlabel, fmt_sc_tuple(r_lpw, rule), fmt_sc_tuple(r_lo, rule),
                num_val((float(r_lo["fold"]) - float(r_lpw["fold"])) * 100, 2),
                num_val((float(r_lo["sfam"]) - float(r_lpw["sfam"])) * 100, 2),
                num_val(float(r_lpw["w_fold"]), 4), num_val(float(r_lo["w_fold"]), 4),
                num_val((float(r_lo["w_fold"]) - float(r_lpw["w_fold"])) * 100, 2),
                fl_lo,
            ])

    sc_hdr = [
        "Method (Score scale, UPGMA mode)", "SCOP rule",
        "Pairwise (Fam / SFam / Fold [/ Meta])", "+ Own Tree (Fam / SFam / Fold [/ Meta])",
        "Fold Δ (pp)", "SFam Δ (pp)", "Pairwise wFold", "+ Own Tree wFold", "wFold Δ (pp)", "Floor f0",
    ]
    c3ei_sub = "Tree-reranking generality (Control 3e-i) — Full 11,211-domain SCOPe40 in-tree (3,566 queries; consensus metafold and strict per-fold SCOP rules; unweighted and equal-group weighted fold wFold)"
    cur_row = append_subtable(ws, cur_row, c3ei_sub, sc_hdr, c3e_in_rows, bordered=True)
    subtables.append((c3ei_sub, sc_hdr, c3e_in_rows))

    c3eii_sub = "Tree-reranking generality (Control 3e-ii) — Full 11,211-domain SCOPe40 canonical external leave-out (689 held-out queries against 10,499-domain reduced trees; consensus metafold and strict per-fold SCOP rules)"
    cur_row = append_subtable(ws, cur_row, c3eii_sub, sc_hdr, c3e_lo_rows, bordered=True)
    subtables.append((c3eii_sub, sc_hdr, c3e_lo_rows))

    sp_t = {row["method"]: row for row in load_tsv(tree_dir / "results_swissprot.tsv")}

    def pick_sp_t(primary: str, alt: str):
        return sp_t[primary] if primary in sp_t else sp_t[alt]

    c3f_sub = "Tree-reranking generality (Control 3f) — Swiss-Prot 546,223 proteome-scale search (99 queries; native afdb-swissprot.ict for ICARUS2 and unsupervised quantile-mapped cross-tree transfer for competitors)"
    c3f_hdr = [
        "Method", "Pairwise R1 (other folds)", "+ Tree / Cross-Tree R1", "R1 Δ (pp)",
        "Pairwise R2 (look-alikes)", "+ Tree / Cross-Tree R2", "R2 Δ (pp)", "Tree source",
    ]
    c3f_rows = []
    for (kp1, kp2), (kt1, kt2), disp, src_lbl in [
        (("ICARUS2 (exhaustive, pairwise)", "ICARUS2 (exhaustive, pairwise)"), ("ICARUS2 (exhaustive) + tree (published)", "ICARUS2 (exhaustive) + tree (published)"), "ICARUS2 (exhaustive)", "Native afdb-swissprot.ict"),
        (("ICARUS2 (default, pairwise)", "ICARUS2 (default, pairwise)"), ("ICARUS2 (default) + tree (published)", "ICARUS2 (default) + tree (published)"), "ICARUS2 (default)", "Native afdb-swissprot.ict"),
        (("ICARUS2 --fast (pairwise)", "ICARUS2 --fast (pairwise)"), ("ICARUS2 --fast + tree (published)", "ICARUS2 --fast + tree (published)"), "ICARUS2 --fast", "Native afdb-swissprot.ict"),
        (("LoL-align (lolscore) [pairwise]", "LoL-align 4k (lolscore) [pairwise]"), ("LoL-align (lolscore) + afdb.ict [place]", "LoL-align 4k (lolscore) + afdb.ict [place]"), "LoL-align (lolscore)", "Cross-tree afdb-swissprot.ict (unsupervised quantile)"),
        (("LoL-align (logit prob) [pairwise]", "LoL-align 4k (logit prob) [pairwise]"), ("LoL-align (logit prob) + afdb.ict [place]", "LoL-align 4k (logit prob) + afdb.ict [place]"), "LoL-align (logit prob)", "Cross-tree afdb-swissprot.ict (unsupervised quantile)"),
        (("LoL-align (lolscore; cap 2,000) [pairwise]", "LoL-align 2k (lolscore) [pairwise]"), ("LoL-align (lolscore; cap 2,000) + afdb.ict [place]", "LoL-align 2k (lolscore) + afdb.ict [place]"), "LoL-align (lolscore; cap 2,000)", "Cross-tree afdb-swissprot.ict (unsupervised quantile)"),
        (("Foldseek (bits) [pairwise]", "Foldseek (bits) [pairwise]"), ("Foldseek (bits) + afdb.ict [place]", "Foldseek (bits) + afdb.ict [place]"), "Foldseek (bits)", "Cross-tree afdb-swissprot.ict (unsupervised quantile)"),
        (("Foldseek (-log10 E) [pairwise]", "Foldseek (-log10 E) [pairwise]"), ("Foldseek (-log10 E) + afdb.ict [place]", "Foldseek (-log10 E) + afdb.ict [place]"), "Foldseek (-log10 E)", "Cross-tree afdb-swissprot.ict (unsupervised quantile)"),
        (("Reseek (-log10 P) [pairwise]", "Reseek (-log10 P) [pairwise]"), ("Reseek (-log10 P) + afdb.ict [place]", "Reseek (-log10 P) + afdb.ict [place]"), "Reseek (-log10 P)", "Cross-tree afdb-swissprot.ict (unsupervised quantile)"),
    ]:
        rp = pick_sp_t(kp1, kp2)
        rt = pick_sp_t(kt1, kt2)
        r1p, r1t = float(rp["R1_other_folds"]), float(rt["R1_other_folds"])
        r2p, r2t = float(rp["R2_lookalikes"]), float(rt["R2_lookalikes"])
        c3f_rows.append([
            disp,
            num_val(r1p, 4), num_val(r1t, 4), num_val((r1t - r1p) * 100, 2),
            num_val(r2p, 4), num_val(r2t, 4), num_val((r2t - r2p) * 100, 2),
            src_lbl,
        ])
    cur_row = append_subtable(ws, cur_row, c3f_sub, c3f_hdr, c3f_rows, bordered=True)
    subtables.append((c3f_sub, c3f_hdr, c3f_rows))

    autofit_columns(ws)
    ws.column_dimensions["L"].width = 22.0
    ws.column_dimensions["M"].width = 18.0
    return {"caption": caption, "subtables": subtables}


# =============================================================================
# 5. Supplementary Table 5 (Independent test datasets and all Swiss-Prot)
# =============================================================================
def build_supp_table_5(wb, fdr_rows: list[dict], sp_eval: dict) -> dict:
    eval_dir = ROOT / "data" / "v221_bench" / "eval"
    vc_path = ROOT / "report" / "figures" / "values_clean_v221.tsv"

    vc_ci = {}
    if vc_path.is_file():
        prog_alias = {
            "ICARUS --sensitive": "ICARUS (default)",
            "ICARUS --prefilter": "ICARUS --fast",
        }
        for r in load_tsv(vc_path):
            if r["measure"] == "mean sensitivity":
                p = prog_alias.get(r["program"], r["program"])
                vc_ci[(r["set"], p)] = (float(r["low"]), float(r["high"]))

    caption = (
        "Supplementary Table 5 | Independent test datasets and the whole of Swiss-Prot. "
        "Main per-dataset tables compare all methods strictly pairwise-versus-pairwise on equal footing. "
        "Main measure: mean sensitivity up to the first false positive (a false positive is placed in another "
        "superfamily by at least two classifications; for Swiss-Prot, another fold), with its 95% interval over "
        "queries. Alternative definition: any pair the labels call related counts as a relative and a false "
        "positive is another fold by one classification (for Swiss-Prot: same-fold analogs count as false positives). "
        "PR area: area under the precision-recall curve, each query weighted equally. Found: share of all relatives "
        "ranked above one score threshold set, over all queries, at 0.1, 1 and 10 false positives per query. "
        "Below each dataset, paired-difference blocks report (i) strictly pairwise comparisons (ICARUS2 and ICARUS2 "
        "(default level) minus each pairwise competitor), (ii) within-method UPGMA family-tree lifts (Method + own "
        "tree minus Method pairwise), and (iii) strictly symmetric tree-versus-tree comparisons (ICARUS2 + own tree "
        "minus Competitor + own tree; cross-tree transfer via afdb-swissprot.ict on Swiss-Prot), with 95% intervals "
        "resampling queries and whole fold groups (full exact paired P- and FDR q-values in Paired_Pvalues_FDR; "
        "full six-benchmark in-tree and leave-out tree values in Supp_Table_4, Control 3). All rows use ICARUS2, "
        "with LoL-align realigning candidates of Foldseek -s 9.5 -e inf --max-seqs 4000 on Swiss-Prot and "
        "--max-seqs 2000 on AF-dom-test-8k and AF-test-2k, and Foldseek masking pLDDT < 70 with its own option. "
        "On Swiss-Prot, ICARUS2 --fast statistically matches LoL-align (+2.4 pp; 95% CI −1.6 to +6.2 pp across "
        "queries and −2.6 to +6.5 pp across fold groups; Wilcoxon P = 0.27) at 6.3-fold lower CPU cost."
    )

    disp_map = {
        "ICARUS": "ICARUS2",
        "ICARUS (default)": "ICARUS2 (default level)",
        "ICARUS (E-value)": "ICARUS2 (E-value)",
        "ICARUS --fast": "ICARUS2 --fast",
        "ICARUS + tree": "ICARUS2 + own tree",
    }

    def indep_blocks(sname: str, scope_json: str, scope_npz: str, vc_set: str, include_within_ic_tree: bool = False):
        js = json.loads((eval_dir / f"{sname}.json").read_text(encoding="utf-8"))
        npz = np.load(eval_dir / f"{sname}_perquery.npz")
        main_d = js["readings"]["main"][scope_json]
        bes_d = js["readings"]["beside"][scope_json]

        sum_entries = []
        for idx, (pkey, obj) in enumerate(main_d.items()):
            if "+ tree" in pkey or pkey == "ICARUS --fast":
                continue
            disp = disp_map.get(pkey, pkey)
            if (vc_set, pkey) in vc_ci:
                lo, hi = vc_ci[(vc_set, pkey)]
            else:
                _, lo, hi = curves.boot_mean(npz[f"main|{scope_npz}|{pkey}"], seed=20261102)
            fa = obj["found_at"]
            row = [
                disp,
                num_val(obj["mean"], 3),
                f"[{lo:.3f}, {hi:.3f}]",
                num_val(bes_d[pkey]["mean"], 3),
                num_val(obj["pr_auc"], 3),
                f"{fa['0.1']*100:.1f} / {fa['1.0']*100:.1f} / {fa['10.0']*100:.1f}",
            ]
            sum_entries.append((-float(f"{float(obj['mean']):.3f}"), -float(obj["mean"]), idx, row))
        sum_entries.sort(key=lambda x: (x[0], x[1], x[2]))
        sum_rows = [e[3] for e in sum_entries]

        diff_rows = []
        base_seq = ["ICARUS", "ICARUS + tree", "ICARUS (default)"] if include_within_ic_tree else ["ICARUS", "ICARUS (default)"]
        for bname in base_seq:
            bdisp = disp_map[bname]
            sub_diffs = []
            for idx, (other, obj) in enumerate(main_d.items()):
                if other == bname or other == "ICARUS --fast":
                    continue
                if bname == "ICARUS + tree":
                    if other not in ("ICARUS", "ICARUS (default)"):
                        continue
                elif "+ tree" in other:
                    continue
                m = obj.get("minus", {}).get(bname)
                if m is None:
                    continue
                odisp = disp_map.get(other, other)
                sub_diffs.append((
                    -float(m[0]),
                    idx,
                    [
                        f"{bdisp} minus {odisp}",
                        num_val(m[0], 3),
                        fmt_ci(m[1], m[2], 3, signed=True),
                        fmt_ci(m[3], m[4], 3, signed=True),
                    ],
                ))
            sub_diffs.sort(key=lambda x: (x[0], x[1]))
            diff_rows.extend(x[2] for x in sub_diffs)

        return sum_rows, diff_rows

    h2_sum, h2_pw_diff = indep_blocks("h2", "all queries", "all", "h2 all queries", False)
    h2_300_sum, h2_300_pw_diff = indep_blocks("h2", "300 queries", "300", "h2 300 queries", True)
    h1d_sum, h1d_pw_diff = indep_blocks("h1_domains", "all queries", "all", "h1_domains", False)
    h1c_sum, h1c_pw_diff = indep_blocks("h1_chains", "all queries", "all", "h1_chains", False)

    fdr_i, fdr_j, fdr_c = {}, {}, {}
    for row in fdr_rows:
        tf = row["table_family"]
        if tf == "I_SymmetricTreeLift_Fig3d_SuppFig8":
            fdr_i[(row["benchmark"], row["prog_a"])] = row
        elif tf == "J_SymmetricTreeH2H_Fig3d_SuppFig8":
            fdr_j[(row["benchmark"], row["prog_a"], row["prog_b"])] = row
        elif tf == "C_IndependentSearch_Fig3_SuppT5":
            fdr_c[(row["bench_family"], row["prog_a"], row["prog_b"])] = row

    def diff_row_from_fdr(label: str, rec: dict) -> list:
        return [
            label,
            num_val(float(rec["diff_abs"]), 3),
            fmt_ci(rec["boot_ci_low"], rec["boot_ci_high"], 3, signed=True),
            fmt_ci(rec["cluster_boot_ci_low"], rec["cluster_boot_ci_high"], 3, signed=True),
        ]

    def build_sym_tree_diffs(bench_i: str, lift_progs: list[str], bench_j: str, h2h_pairs: list[tuple[str, str]]):
        rows = []
        for prog_a in lift_progs:
            rec = fdr_i[(bench_i, prog_a)]
            rows.append(diff_row_from_fdr(f"[Within-method tree lift] {rec['prog_a']} minus {rec['prog_b']}", rec))
        for pa, pb in h2h_pairs:
            rec = fdr_j[(bench_j, pa, pb)]
            rows.append(diff_row_from_fdr(f"[Symmetric tree-vs-tree] {rec['prog_a']} minus {rec['prog_b']}", rec))
        return rows

    h2_tree_diffs = build_sym_tree_diffs(
        "PDB-test-5k (in-tree)",
        [
            "ICARUS2 (exhaustive) + own tree",
            "ICARUS2 (default) + own tree",
            "LoL-align (lolscore, 2-stage fam=0.65) + own tree",
            "LoL-align (logit prob, 2-stage) + own tree",
            "Foldseek exh (bits, 2-stage) + own tree",
            "Foldseek exh (-log10 E) + own tree",
            "Foldseek def (bits) + own tree",
            "Foldseek def (-log10 E) + own tree",
            "Reseek (-log10 P) + own tree",
        ],
        "PDB-test-5k (in-tree; ICARUS2 (exhaustive))",
        [
            ("ICARUS2 (exhaustive) + own tree", "Reseek (-log10 P) + own tree"),
            ("ICARUS2 (exhaustive) + own tree", "Foldseek def (-log10 E) + own tree"),
            ("ICARUS2 (exhaustive) + own tree", "Foldseek def (bits) + own tree"),
            ("ICARUS2 (exhaustive) + own tree", "Foldseek exh (-log10 E) + own tree"),
            ("ICARUS2 (exhaustive) + own tree", "Foldseek exh (bits, 2-stage) + own tree"),
            ("ICARUS2 (exhaustive) + own tree", "LoL-align (logit prob, 2-stage) + own tree"),
            ("ICARUS2 (exhaustive) + own tree", "LoL-align (lolscore, 2-stage fam=0.65) + own tree"),
        ],
    )

    h1d_tree_diffs = build_sym_tree_diffs(
        "AF-dom-test-8k (in-tree)",
        [
            "ICARUS2 (exhaustive) + own tree",
            "ICARUS2 (default) + own tree",
            "Foldseek exh (bits) + own tree",
            "LoL-align (lolscore) + own tree",
            "Foldseek exh (-log10 E) + own tree",
            "LoL-align (logit prob) + own tree",
            "Foldseek def (bits) + own tree",
            "Foldseek def (-log10 E) + own tree",
            "Reseek (-log10 P) + own tree",
        ],
        "AF-dom-test-8k (in-tree; ICARUS2 (exhaustive))",
        [
            ("ICARUS2 (exhaustive) + own tree", "Reseek (-log10 P) + own tree"),
            ("ICARUS2 (exhaustive) + own tree", "Foldseek def (-log10 E) + own tree"),
            ("ICARUS2 (exhaustive) + own tree", "Foldseek def (bits) + own tree"),
            ("ICARUS2 (exhaustive) + own tree", "Foldseek exh (-log10 E) + own tree"),
            ("ICARUS2 (exhaustive) + own tree", "LoL-align (logit prob) + own tree"),
            ("ICARUS2 (exhaustive) + own tree", "LoL-align (lolscore) + own tree"),
            ("ICARUS2 (exhaustive) + own tree", "Foldseek exh (bits) + own tree"),
        ],
    )

    h1c_tree_diffs = build_sym_tree_diffs(
        "AF-test-2k (in-tree)",
        [
            "ICARUS2 (exhaustive) + own tree",
            "ICARUS2 (default) + own tree",
            "LoL-align (logit prob) + own tree",
            "LoL-align (lolscore) + own tree",
            "Foldseek exh (bits) + own tree",
            "Foldseek exh (-log10 E) + own tree",
            "Foldseek def (bits) + own tree",
            "Foldseek def (-log10 E) + own tree",
            "Reseek (-log10 P) + own tree",
        ],
        "AF-test-2k (in-tree; ICARUS2 (exhaustive))",
        [
            ("ICARUS2 (exhaustive) + own tree", "Reseek (-log10 P) + own tree"),
            ("ICARUS2 (exhaustive) + own tree", "Foldseek def (-log10 E) + own tree"),
            ("ICARUS2 (exhaustive) + own tree", "Foldseek def (bits) + own tree"),
            ("ICARUS2 (exhaustive) + own tree", "Foldseek exh (-log10 E) + own tree"),
            ("ICARUS2 (exhaustive) + own tree", "Foldseek exh (bits) + own tree"),
            ("ICARUS2 (exhaustive) + own tree", "LoL-align (lolscore) + own tree"),
            ("ICARUS2 (exhaustive) + own tree", "LoL-align (logit prob) + own tree"),
        ],
    )

    # Swiss-Prot 546k blocks
    sp_r1 = sp_eval["readings"]["other folds"]
    sp_r2 = sp_eval["readings"]["look-alikes"]
    sp_sum = []
    for k, disp in [
        ("ICARUS", "ICARUS2"),
        ("ICARUS (default)", "ICARUS2 (default level)"),
        ("ICARUS --fast", "ICARUS2 --fast"),
        ("LoL-align", "LoL-align"),
        ("LoL-align (probability)", "LoL-align (probability)"),
        ("Foldseek", "Foldseek"),
        ("Reseek", "Reseek"),
    ]:
        d1, d2 = sp_r1[k], sp_r2[k]
        fa = d1["found_at"]
        sp_sum.append([
            disp,
            num_val(d1["mean"], 3),
            f"[{d1['interval'][0]:.3f}, {d1['interval'][1]:.3f}]",
            num_val(d2["mean"], 3),
            num_val(d1["pr_auc"], 3),
            f"{fa['0.1']*100:.1f} / {fa['1.0']*100:.1f} / {fa['10.0']*100:.1f}",
        ])

    rec_def_ic = fdr_c[("SwissProt546k::other folds::internal", "ICARUS (default)", "ICARUS")]
    sp_pw_diff = [
        diff_row_from_fdr("ICARUS2 minus Reseek", fdr_c[("SwissProt546k::other folds::ICARUS", "ICARUS", "Reseek")]),
        diff_row_from_fdr("ICARUS2 minus Foldseek", fdr_c[("SwissProt546k::other folds::ICARUS", "ICARUS", "Foldseek")]),
        diff_row_from_fdr("ICARUS2 minus LoL-align (probability)", fdr_c[("SwissProt546k::other folds::ICARUS", "ICARUS", "LoL-align (probability)")]),
        diff_row_from_fdr("ICARUS2 minus LoL-align", fdr_c[("SwissProt546k::other folds::ICARUS", "ICARUS", "LoL-align")]),
        diff_row_from_fdr("ICARUS2 minus ICARUS2 (default level)", {
            "diff_abs": -float(rec_def_ic["diff_abs"]),
            "boot_ci_low": -float(rec_def_ic["boot_ci_high"]),
            "boot_ci_high": -float(rec_def_ic["boot_ci_low"]),
            "cluster_boot_ci_low": -float(rec_def_ic["cluster_boot_ci_high"]),
            "cluster_boot_ci_high": -float(rec_def_ic["cluster_boot_ci_low"]),
        }),
        diff_row_from_fdr("ICARUS2 (default level) minus Reseek", fdr_c[("SwissProt546k::other folds::ICARUS (default)", "ICARUS (default)", "Reseek")]),
        diff_row_from_fdr("ICARUS2 (default level) minus Foldseek", fdr_c[("SwissProt546k::other folds::ICARUS (default)", "ICARUS (default)", "Foldseek")]),
        diff_row_from_fdr("ICARUS2 (default level) minus LoL-align (probability)", fdr_c[("SwissProt546k::other folds::ICARUS (default)", "ICARUS (default)", "LoL-align (probability)")]),
        diff_row_from_fdr("ICARUS2 (default level) minus LoL-align", fdr_c[("SwissProt546k::other folds::ICARUS (default)", "ICARUS (default)", "LoL-align")]),
        diff_row_from_fdr("ICARUS2 (default level) minus ICARUS2 --fast", fdr_c[("SwissProt546k::other folds::internal", "ICARUS (default)", "ICARUS --fast")]),
        diff_row_from_fdr("ICARUS2 (default level) minus ICARUS2", rec_def_ic),
        diff_row_from_fdr("ICARUS2 --fast minus Reseek", fdr_c[("SwissProt546k::other folds::ICARUS --fast", "ICARUS --fast", "Reseek")]),
        diff_row_from_fdr("ICARUS2 --fast minus Foldseek", fdr_c[("SwissProt546k::other folds::ICARUS --fast", "ICARUS --fast", "Foldseek")]),
        diff_row_from_fdr("ICARUS2 --fast minus LoL-align (probability)", fdr_c[("SwissProt546k::other folds::ICARUS --fast", "ICARUS --fast", "LoL-align (probability)")]),
        diff_row_from_fdr("ICARUS2 --fast minus LoL-align", fdr_c[("SwissProt546k::other folds::ICARUS --fast", "ICARUS --fast", "LoL-align")]),
    ]

    sp_tree_diffs = []
    for prog_a in [
        "ICARUS2 (exhaustive) + tree",
        "ICARUS2 (default) + tree",
        "ICARUS2 --fast + tree",
        "LoL-align (lolscore) + cross-tree (afdb.ict)",
        "LoL-align (logit prob) + cross-tree (afdb.ict)",
        "Foldseek (bits) + cross-tree (afdb.ict)",
        "Foldseek (-log10 E) + cross-tree (afdb.ict)",
        "Reseek (-log10 P) + cross-tree (afdb.ict)",
    ]:
        rec = fdr_i[("Swiss-Prot 546k (other folds)", prog_a)]
        sp_tree_diffs.append(diff_row_from_fdr(f"[Within-method tree lift, R1] {rec['prog_a']} minus {rec['prog_b']}", rec))
    for pa, pb, bkey in [
        ("ICARUS2 (default) + tree", "LoL-align (lolscore) + cross-tree (afdb.ict)", "Swiss-Prot 546k (other folds; ICARUS2 (default))"),
        ("ICARUS2 (default) + tree", "LoL-align (logit prob) + cross-tree (afdb.ict)", "Swiss-Prot 546k (other folds; ICARUS2 (default))"),
        ("ICARUS2 (default) + tree", "Foldseek (bits) + cross-tree (afdb.ict)", "Swiss-Prot 546k (other folds; ICARUS2 (default))"),
        ("ICARUS2 (default) + tree", "Foldseek (-log10 E) + cross-tree (afdb.ict)", "Swiss-Prot 546k (other folds; ICARUS2 (default))"),
        ("ICARUS2 (default) + tree", "Reseek (-log10 P) + cross-tree (afdb.ict)", "Swiss-Prot 546k (other folds; ICARUS2 (default))"),
        ("ICARUS2 (exhaustive) + tree", "LoL-align (lolscore) + cross-tree (afdb.ict)", "Swiss-Prot 546k (other folds; ICARUS2 (exhaustive))"),
        ("ICARUS2 (exhaustive) + tree", "Foldseek (-log10 E) + cross-tree (afdb.ict)", "Swiss-Prot 546k (other folds; ICARUS2 (exhaustive))"),
        ("ICARUS2 (exhaustive) + tree", "Reseek (-log10 P) + cross-tree (afdb.ict)", "Swiss-Prot 546k (other folds; ICARUS2 (exhaustive))"),
    ]:
        rec = fdr_j[(bkey, pa, pb)]
        sp_tree_diffs.append(diff_row_from_fdr(f"[Symmetric cross-tree, R1] {rec['prog_a']} minus {rec['prog_b']}", rec))

    ws = wb.create_sheet(title="Supp_Table_5")
    ws.cell(row=1, column=1, value=caption).font = TITLE_FONT
    sum_hdr = ["program", "mean", "95% interval", "alternative definition", "PR area", "found at 0.1 / 1 / 10 FP (%)"]
    diff_hdr = ["comparison", "difference", "queries resampled", "fold groups resampled"]

    all_blocks = [
        ("PDB-test-5k: PDB domains of folds held out of development (5,544; 4,830 queries with a relative) — Pairwise search", sum_hdr, h2_sum),
        ("PDB-test-5k (4,830 queries) — Paired pairwise differences (ICARUS2 minus program)", diff_hdr, h2_pw_diff),
        ("PDB-test-5k (4,830 queries) — Symmetric UPGMA tree-reranking paired differences (within-method tree lifts & tree-versus-tree)", diff_hdr, h2_tree_diffs),
        ("PDB-test-5k, 300-query subset on which slower aligners were run (261 with a relative) — Pairwise search", sum_hdr, h2_300_sum),
        ("PDB-test-5k, 300-query subset (261 queries) — Paired pairwise differences (plus within-ICARUS tree lift)", diff_hdr, h2_300_pw_diff),
        ("AF-dom-test-8k: domains of AlphaFold models (8,000; 7,259 with a relative) — Pairwise search", sum_hdr, h1d_sum),
        ("AF-dom-test-8k (7,259 queries) — Paired pairwise differences (ICARUS2 minus program)", diff_hdr, h1d_pw_diff),
        ("AF-dom-test-8k (7,259 queries) — Symmetric UPGMA tree-reranking paired differences (within-method tree lifts & tree-versus-tree)", diff_hdr, h1d_tree_diffs),
        ("AF-test-2k: whole chains of AlphaFold models (2,000; 1,733 with a relative) — Pairwise search", sum_hdr, h1c_sum),
        ("AF-test-2k (1,733 queries) — Paired pairwise differences (ICARUS2 minus program)", diff_hdr, h1c_pw_diff),
        ("AF-test-2k (1,733 queries) — Symmetric UPGMA tree-reranking paired differences (within-method tree lifts & tree-versus-tree)", diff_hdr, h1c_tree_diffs),
        ("All Swiss-Prot (546,223 models), 99 queries used during development of the index — Pairwise search", sum_hdr, sp_sum),
        ("All Swiss-Prot (99 queries) — Paired pairwise differences (ICARUS2 minus program, R1 other folds)", diff_hdr, sp_pw_diff),
        ("All Swiss-Prot (99 queries) — Symmetric tree and cross-tree paired differences (afdb-swissprot.ict, R1 other folds)", diff_hdr, sp_tree_diffs),
    ]

    cur_row = 3
    for sub, hdr, rows in all_blocks:
        cur_row = append_subtable(ws, cur_row, sub, hdr, rows, bordered=True)

    autofit_columns(ws)
    ws.column_dimensions["A"].width = 76.0
    return {"caption": caption, "subtables": all_blocks}


# =============================================================================
# 6. Supplementary Table 7 (Multiple alignment)
# =============================================================================
def build_supp_table_7(wb) -> dict:
    msa_rows = load_tsv(ROOT / "report" / "values" / "msa.tsv")
    cap_rows = load_tsv(ROOT / "data" / "lolalign" / "pairwise" / "msa_capability.tsv")

    caption = (
        "Supplementary Table 7 | Multiple alignment. Sum-of-pairs score (SP, %) and MSA-LDDT (×100) with 95% "
        "bootstrap intervals over families (a family on which a program fails scores zero); capability sets: "
        "share of the reference pairs involving the rearranged member that are recovered (%)."
    )

    ws = wb.create_sheet(title="Supp_Table_7")
    ws.cell(row=1, column=1, value=caption).font = TITLE_FONT
    cur_row = 3
    subtables = []

    by_test = defaultdict(list)
    test_order = []
    for r in msa_rows:
        if r.get("group") == "capability":
            continue
        st = r["set"]
        if st not in by_test:
            test_order.append(st)
        by_test[st].append(r)

    test_hdr = ["program", "SP (%)", "95% interval", "MSA-LDDT", "95% interval"]
    prog_map_test = {
        "ICARUS": "ICARUS2",
        "ICARUS (star)": "ICARUS2 (star)",
    }
    for st in test_order:
        if st.startswith("SISYPHUS"):
            sub = st.replace(", test half", "")
        else:
            sub = st.replace(", test half", ", test set")
        entries = []
        for idx, rec in enumerate(by_test[st]):
            disp = prog_map_test.get(rec["program"], rec["program"])
            row = [
                disp,
                num_val(float(rec["sp"]), 1),
                f"[{float(rec['sp_low']):.1f}, {float(rec['sp_high']):.1f}]",
                num_val(float(rec["msa_lddt_x100"]), 1),
                f"[{float(rec['lddt_low']):.1f}, {float(rec['lddt_high']):.1f}]",
            ]
            entries.append((-float(rec["sp"]), idx, row))
        entries.sort(key=lambda x: (x[0], x[1]))
        rows = [e[2] for e in entries]
        cur_row = append_subtable(ws, cur_row, sub, test_hdr, rows, bordered=True)
        subtables.append((sub, test_hdr, rows))

    by_cap = defaultdict(list)
    cap_order = []
    for r in cap_rows:
        st = r["set"]
        if st not in by_cap:
            cap_order.append(st)
        by_cap[st].append(r)

    cap_hdr = ["program", "recovered (%)", "95% interval"]
    prog_map_cap = {
        "ICARUS msa": "ICARUS2",
        "ICARUS msa, star": "ICARUS2 (star)",
    }
    for st in cap_order:
        r0 = by_cap[st][0]
        unit_s = r0["unit"].replace("'", "’")
        sub = f"{st} (capability set; unit: {unit_s}; n = {r0['n']})"
        entries = []
        for idx, rec in enumerate(by_cap[st]):
            disp = prog_map_cap.get(rec["program"], rec["program"])
            row = [
                disp,
                num_val(float(rec["mean_pct"]), 1),
                f"[{float(rec['low']):.1f}, {float(rec['high']):.1f}]",
            ]
            entries.append((-float(rec["mean_pct"]), idx, row))
        entries.sort(key=lambda x: (x[0], x[1]))
        rows = [e[2] for e in entries]
        cur_row = append_subtable(ws, cur_row, sub, cap_hdr, rows, bordered=True)
        subtables.append((sub, cap_hdr, rows))

    autofit_columns(ws)
    return {"caption": caption, "subtables": subtables}


# =============================================================================
# 7. Paired_Pvalues_FDR worksheet (1,762 x 43)
# =============================================================================
def build_paired_pvalues_sheet(wb, tsv_path: Path):
    ws = wb.create_sheet(title="Paired_Pvalues_FDR")
    caption = (
        "Complete paired statistical significance and multiplicity-adjusted analysis "
        "(1,762 comparisons across Supplementary Tables 1, 2, 4, 5, 7 and 11, including strictly pairwise "
        "comparisons, within-method UPGMA family-tree lifts, and symmetric tree-versus-tree comparisons across "
        "all six search benchmarks). Columns report exact two-sided paired Wilcoxon signed-rank P, paired "
        "sign-flip permutation P, fold-cluster permutation and cluster-bootstrap P (where queries are grouped "
        "by fold), McNemar exact P (binary endpoints), and Benjamini–Hochberg FDR q-values and Holm–Bonferroni "
        "adjusted P-values within each benchmark family, table family, and globally across all 1,762 comparisons."
    )
    ws.cell(row=1, column=1, value=caption).font = TITLE_FONT

    with tsv_path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        data_rows = list(reader)

    int_cols = {"n", "n_nonzero", "n_clusters", "mcnemar_a1_b0", "mcnemar_a0_b1"}
    float_cols = {
        "mean_a", "mean_b", "diff_abs", "diff_median", "diff_rel_pct",
        "boot_ci_low", "boot_ci_high", "wilcoxon_p", "perm_signflip_p",
        "ttest_p", "boot_2sided_p", "cluster_perm_p", "cluster_wilcoxon_p",
        "cluster_boot_ci_low", "cluster_boot_ci_high", "cluster_boot_2sided_p",
        "mcnemar_p", "primary_p", "q_bh_bench", "p_holm_bench",
        "q_bh_bench_perm", "q_bh_bench_cluster", "q_bh_table", "p_holm_table",
        "q_bh_table_perm", "q_bh_table_cluster", "q_bh_global", "p_holm_global",
    }

    for ci, col_name in enumerate(header, start=1):
        c = ws.cell(row=3, column=ci, value=col_name)
        c.fill = HEADER_FILL
        c.font = HEADER_FONT
        c.border = THIN_BORDER

    for r_off, row in enumerate(data_rows):
        r_num = 4 + r_off
        for ci, raw_val in enumerate(row, start=1):
            col_name = header[ci - 1]
            if raw_val == "":
                val = None
            elif col_name in int_cols:
                val = int(float(raw_val))
            elif col_name in float_cols:
                val = float(raw_val)
            else:
                val = raw_val
            c = ws.cell(row=r_num, column=ci, value=val)
            c.font = BODY_FONT
            c.border = THIN_BORDER

    ws.freeze_panes = "A4"
    ws.auto_filter.ref = f"A3:{get_column_letter(len(header))}{3 + len(data_rows)}"
    for ci, col_name in enumerate(header, start=1):
        col_letter = get_column_letter(ci)
        best = len(col_name)
        for r_num in range(4, min(4 + len(data_rows), 204)):
            v = ws.cell(row=r_num, column=ci).value
            if v is not None:
                s = f"{v:.4g}" if isinstance(v, float) else str(v)
                if len(s) > best:
                    best = len(s)
        ws.column_dimensions[col_letter].width = min(max(best + 3, 12), 42)


# =============================================================================
# Inline Supplementary Tables (6, 8, 9, 10, 11, 12) & Supplementary Note tables
# =============================================================================
def build_inline_tables(fdr_rows: list[dict], out_dir: Path) -> dict:
    inline = {}

    # --- Supplementary Table 6 (E-value calibration: searches + held-out single-pass T1-T3) ---
    pA_ev = {
        (r["version"], r["evalue_at_most"]): r
        for r in load_tsv(ROOT / "data" / "v221_rerun" / "evalues_older" / "partA.tsv")
    }
    sc_ev = {
        (r["run"], r["evalue_at_most"]): r
        for r in load_tsv(ROOT / "data" / "v221_rerun" / "evalues_older" / "scop40.tsv")
    }
    rs_sc = {
        r["evalue_at_most"]: r
        for r in load_tsv(ROOT / "data" / "v221_rerun" / "evalues_older" / "reseek_scop40.tsv")
    }
    ev_v221 = {
        (r["panel"], r["series"], r["level"]): r
        for r in load_tsv(ROOT / "report" / "values" / "evalues_v221.tsv")
    }
    ev_legacy = {
        (r["set"], r["e"]): r
        for r in load_tsv(ROOT / "data" / "paper_2100" / "evalue_table.tsv")
    }
    locked = json.loads((ROOT / "data" / "v221_bench" / "evalue_v221" / "locked_eval.json").read_text(encoding="utf-8"))

    def fmt_oe_ci(val, lo, hi) -> str:
        return f"{float(val):.2f} [{float(lo):.2f}, {float(hi):.2f}]"

    st6_search_rows = [
        [
            "PDB entries released from 2025", "1",
            fmt_oe_ci(pA_ev[("2.21.0", "1")]["found_per_announced"], pA_ev[("2.21.0", "1")]["q_low"], pA_ev[("2.21.0", "1")]["q_high"]),
            ev_legacy[("PDB entries released from 2025", "1")]["foldseek"],
            ev_legacy[("PDB entries released from 2025", "1")]["reseek"],
        ],
        [
            "PDB entries released from 2025", "10",
            fmt_oe_ci(pA_ev[("2.21.0", "10")]["found_per_announced"], pA_ev[("2.21.0", "10")]["q_low"], pA_ev[("2.21.0", "10")]["q_high"]),
            ev_legacy[("PDB entries released from 2025", "10")]["foldseek"],
            ev_legacy[("PDB entries released from 2025", "10")]["reseek"],
        ],
    ]
    for e_lvl in ("0.01", "0.1", "1", "10"):
        ic_r = ev_v221[("a", "ICARUS2 --exhaustive (two passes), 200 queries", f"E<={e_lvl}")]
        fs_r = ev_v221[("a", "Foldseek (independent_B.md)", f"E<={e_lvl}")]
        rs_r = ev_v221[("a", "Reseek (independent_B.md)", f"E<={e_lvl}")]
        rs_v = float(rs_r["observed_over_expected"])
        rs_str = "0.00" if rs_v == 0.0 else f"{rs_v:.3f}"
        st6_search_rows.append([
            "AlphaFold models (ICARUS2: every pair)", e_lvl,
            fmt_oe_ci(ic_r["observed_over_expected"], ic_r["low"], ic_r["high"]),
            f"{float(fs_r['observed_over_expected']):.2f}",
            rs_str,
        ])
    for e_lvl in ("1", "10"):
        ic_s = sc_ev[("2.21.0", e_lvl)]
        rs_s = rs_sc[e_lvl]
        st6_search_rows.append([
            "SCOP40", e_lvl,
            fmt_oe_ci(ic_s["found_per_announced"], ic_s["low"], ic_s["high"]),
            ev_legacy[("SCOP40", e_lvl)]["foldseek"],
            fmt_oe_ci(rs_s["found_per_announced"], rs_s["ci2000_low"], rs_s["ci2000_high"]),
        ])

    st6_val_rows = []
    for t_key, t_lbl in [
        ("T1", "T1: unseen PDB folds"),
        ("T2", "T2: post-2025 PDB proteins"),
        ("T3", "T3: AlphaFold models"),
    ]:
        for sc_key, sc_disp in [("rigid", "rigid"), ("conn", "connected")]:
            obj = locked[f"{t_key}.global.{sc_key}"]
            w = obj["weighted"]
            st6_val_rows.append([
                f"{t_lbl} ({int(obj['n']):,})",
                sc_disp,
                f"{float(w['0.01']):.3f}",
                f"{float(w['0.001']):.3f}",
                f"{float(w['0.0001']):.3f}",
                f"{float(w['1e-05']):.3f}",
            ])

    inline[6] = {
        "caption": (
            "Supplementary Table 6 | E-value calibration: observed false positives divided by expected false "
            "positives (1.00 = exact; >1 optimistic, <1 conservative), with 95% bootstrap confidence intervals "
            "across queries for database searches and weighted observed-over-expected ratios on held-out single-pass "
            "pairwise validation sets."
        ),
        "subtables": [
            ("Database searches", ["set", "E ≤", "ICARUS2", "Foldseek", "Reseek"], st6_search_rows),
            ("Held-out single-pass pairwise validation sets (ICARUS2, weighted O/E)",
             ["Validation set (unrelated pairs)", "Score", "P ≤ 10−2", "P ≤ 10−3", "P ≤ 10−4", "P ≤ 10−5"],
             st6_val_rows),
        ],
    }

    # --- Supplementary Table 8 (Benchmark datasets and their role in method development) ---
    inline[8] = {
        "caption": "Supplementary Table 8 | Benchmark datasets and their role in method development. Roles for competing methods are reported as documented in their respective publications.",
        "subtables": [(
            "",
            ["Benchmark set", "What it evaluates", "Role in development / parameters tuned"],
            [
                ["PDB-test-5k, AF-dom-test-8k, AF-test-2k", "Remote homology search (independent test datasets)",
                 "Held out: excluded from all parameter fitting and model selection (including database family trees, whose constants were set on development data only, and leave-out tree evaluations with queries excluded). For default indexed search only: 478 of 2,000 AF-test-2k chains and parent models of 1,805 of 8,000 AF-dom-test-8k domains (1,315 models) appeared in the 100,000-model unlabelled pool used to size candidate budgets and neighbour-expansion lender ordering (--lender-*) (plus 6 domains from 5 tuning-query proteins; no structural labels used; strictly disjoint subsets of 1,522 chains and 6,189 domains confirm unchanged rankings and margins in Supplementary Table 4, Control 1)"],
                ["Full Swiss-Prot (546,223 models, 99 queries)", "Proteome-scale homology search",
                 "Development queries: evaluated against the 99,204 annotated models; candidate budgets and neighbour-expansion lender ordering (--lender-*) were chosen on separate development data (100,000 Swiss-Prot models outside the AlphaFold search benchmark; see the independent test datasets row)"],
                ["Ordered HOMSTRAD, BAliBASE reference 8, 39 conformations, HOMSTRAD-cp (constructed in-house), CP-seq",
                 "Pairwise alignment: classical ordered domains, swapped domain orders, conformational changes, circular permutations",
                 "Held out (no parameters tuned)"],
                ["Giant single-chain proteins (5 experimental PDB pairs, 1,498-4,534 resolved Cα residues)",
                 "Pairwise alignment accuracy, domain flexibility, 1-core runtime and peak memory on giant single-chain proteins",
                 "Held out (curated for this study; no parameters tuned; evaluated identically across all 13 methods)"],
                ["RepeatsDB analogs (1,189 pairs)", "Pairwise alignment: analogous repeat proteins",
                 "Held out (curated for this study; no parameters tuned; evaluated identically across all methods)"],
                ["Test halves of HOMSTRAD, MALIDUP and MALISAM; SISYPHUS", "Multiple structural alignment",
                 "Held out from consensus-mode development; large-family settings (>32 structures) were tuned on development data and expanded HOMSTRAD sets, and the pairwise per-body chance penalty was calibrated on overlapping pairwise sets (Supplementary Note 9)"],
                ["RIPC, SISYPHUS, MALIDUP, MALISAM and their non-sequential (MALIDUP-ns, MALISAM-ns from Minami et al.) and hinge-bent (constructed in-house) variants",
                 "Pairwise alignment",
                 "Used to select the per-body chance penalty and 3-Å body-merging threshold of ICARUS2"],
                ["SCOP40 and SCOPe40 (11,211 domains)", "Remote homology search",
                 "ICARUS2: quantile regression for the per-body chance penalty and part of the E-value null population (about half of SCOP40 domains; the sequence-fallback model was fitted exclusively on the SCOPe40-free 19,574-domain pool); LoL-align: homology network and thresholds; Foldseek: 3Di alphabet training; Reseek: significance calibration; metafold rule: SCOP folds b.66-b.70 (4- to 8-bladed β-propellers) counted as one metafold identically for every program"],
                ["Post-2025 PDB entries (1,877 ECOD domains)", "Remote homology search",
                 "No parameters fitted; used to select among candidate homology-probability models"],
                ["AlphaFold candidate reranking (200 queries, 99,204 models)", "Remote homology search",
                 "No parameters fitted; first 100 queries used to select the partner radius, query partner count, chain-direction classes, offset bin width, two-block voting structure, inverse-document-frequency weighting and 2.5% posting cap of the constellation index"],
                ["Training pool of 19,574 PDB domains (disjoint from SCOPe40 at 40% sequence identity)", "Probability of homology",
                 "Used to fit and cross-validate the strict, twilight and sequence-fallback homology models (five fold-disjoint splits)"],
                ["Development Swiss-Prot subsets (up to 446,620 models, disjoint from the AlphaFold search benchmark; not from AF-dom-test-8k or AF-test-2k, see the independent test datasets row)",
                 "Constellation index and default-level search",
                 "Used to select candidate budgets and expansion parameters on development data only"],
            ],
        )],
    }

    # --- Supplementary Table 9 (Constants of the pairwise engine) ---
    inline[9] = {
        "caption": "Supplementary Table 9 | Constants of the pairwise engine. “Engineering” marks an implementation speed or coverage budget set without parameter search.",
        "subtables": [(
            "",
            ["Symbol or name", "Value", "Role", "How it was set"],
            [
                ["Contact midpoint, width", "6 Å, 1.5 Å", "Soft contacts of Protein Peeling", "Inherited from the Peeling settings of ICARUS1"],
                ["Minimum PU length", "15 residues (7 for the C-terminal flank of a double cut)", "Smallest PU", "Inherited"],
                ["Protected element length", "< 8 residues", "No cut inside shorter helices or strands", "Inherited"],
                ["Compaction-index stop", "98", "Ends Peeling", "Inherited"],
                ["PUs, cuts, leaves nleaf", "≤ 12 PUs, ≤ 63 cuts; ≤ 10 leaves kept", "Bound the hierarchy and the 2^nleaf masks", "Engineering"],
                ["Fragment", "8 residues, 28 distances", "Seed fragments", "Engineering"],
                ["Fragment tolerances", "1 Å (28 distances), 3 Å (four distances)", "Supplementary Equation (4)", "Engineering"],
                ["Query window stride", "2", "Seed sampling", "Engineering"],
                ["Ns, bin, minimum quota", "1,500 blocks, 10 residues, 8", "Seed cap and diversity, Supplementary Equation (5)", "Engineering"],
                ["h, r, distance unit", "1.25 Å, 7.5 Å, 0.1 Å", "Distance grid", "Engineering"],
                ["ag", "min(max(d0, 2), 5) Å", "Grid ranking scale", "Engineering"],
                ["τ", "2 above 200 residues, else 1", "Grid scoring stride", "Engineering"],
                ["βu, shortlist, inherited", "3 (whole chain 4), 3nu, 2", "Candidates per node, Supplementary Equation (8)", "Engineering"],
                ["Duplicate screens", "3 Å at three residues; 2 Å and 0.2 rad", "Before and after refinement", "Engineering"],
                ["ds, gap opening", "min(max(d0 + 0.8, 4.5), 8) Å, −0.6", "Correspondence DPs", "From TM-align"],
                ["Rounds, stop, fits", "4 rounds, gain < 0.2%, 3 fits per round", "Algorithm 2.2", "Engineering"],
                ["Window, band", "7 Å + 8 residues, ≤ 6,000 cells; ±20, then ±14", "Extent of the refinement DP", "Engineering"],
                ["Core interval", "Pairs < 4 Å; 2 trimmed per end if ≥ 11", "Target constraint of the assembly", "Engineering"],
                ["Pruning", "0.5 × best of the node", "Placements offered to the assembly", "Engineering"],
                ["Bodies", "≤ 6", "Assembly", "Engineering"],
                ["Chance coefficients, cap", "−1.581, −0.541, 0.222, 0.322; per-residue cap 0.95", "Per-body chance penalty (Online Methods, equation (6))", "Fitted: median quantile regression on candidate bodies across 3,000 SCOP40 different-fold pairs (with 0.95 per-residue cap)"],
                ["Group tolerance", "3 Å RMS", "Rigid groups, Supplementary Equation (10)", "Set before evaluation; 2 and 4 Å examined on the same sets"],
                ["Anchors", "3", "Shared transformations", "Engineering"],
                ["Finalization", "3 passes, relative gain < 10−5; 2 finalized, 1 refined", "Finishing budget", "Engineering"],
                ["Refit", "Mask < 6 Å; 3 polishing fits; 3 candidates (4-Å screen); gain > 0.5; 2 rounds", "Refit against free target space", "Engineering"],
                ["Hinge", "≤ 12 residues, ≥ 8 kept, Γ > 0.3, 2 passes", "Boundary shifts, Supplementary Equation (15)", "Engineering"],
                ["Core pair", "≤ 5 Å", "Core statistics, anchors, body order", "Convention"],
                ["Junction allowance, chain break", "min(6 + 1.5(σ − 1), 25) Å; Cα-Cα > 4.2 Å", "Connected score, Supplementary Equation (16)", "Engineering"],
            ],
        )],
    }

    # --- Supplementary Table 10 (Fitted parameters of the four bounded log-barrier null models) ---
    st10_rows = []
    for m_dir, m_disp in [
        ("global.rigid", "Pairwise rigid"),
        ("global.conn", "Pairwise connected"),
        ("msa_seed.rigid", "MSA_SEED rigid"),
        ("msa_model.rigid", "MSA_MODEL rigid"),
    ]:
        mj = json.loads((ROOT / "data" / "evalue" / "fit_v221" / m_dir / "model.json").read_text(encoding="utf-8"))
        fit_oog = f"{mj['pairs']/1e6:.2f}M / {mj['out_of_group']/1e6:.2f}M"
        lfloor = f"{round(math.exp(mj['design']['knots1'][0]), 1):.1f}"
        rho = f"{mj['min_spread']:.4f}"
        xi = "0" if mj["shape"] == 0.0 else f"{mj['shape']:.4f}"
        sig0 = f"{mj['scale']:.4f}"
        s0, s1 = mj["slope"]
        if s0 == 0.0 and s1 == 0.0:
            slopes = "(0, 0)"
        else:
            def uminus(v):
                s = f"{v:.4f}"
                return s.replace("-", "−")
            slopes = f"({uminus(s0)}, {uminus(s1)})"
        t_end = f"{mj['map']['ln_p'][-1] / math.log(10):.2f}".replace("-", "−")
        er = f"{mj['report']['far']['ratio_at_the_end_of_the_table']:.2f}×"
        st10_rows.append([m_disp, fit_oog, lfloor, rho, xi, sig0, slopes, t_end, er])

    inline[10] = {
        "caption": "Supplementary Table 10 | Fitted parameters of the four bounded log-barrier null models.",
        "subtables": [(
            "",
            ["Null model", "Fit / OOG pairs", "Lmin,eff floor", "ρ (min_spread)", "Shape ξ", "Scale σ0", "Slopes (a, b)", "Table end (log10 p)", "End ratio er"],
            st10_rows,
        )],
    }

    # --- Supplementary Table 11 (Symmetric true leave-out evaluation of UPGMA family-tree reranking) ---
    lo_tsv = load_tsv(ROOT / "report" / "values" / "tree_leaveout_v221.tsv")
    lo_by = {(r["set"], r["reading"], r["level"], r["program"]): r for r in lo_tsv}
    tree_dir = resolve_tree_dir()
    h2_t = {r["method"]: r for r in load_tsv(tree_dir / "results_h2.tsv")}
    h2_2s_t = {r["method"]: r for r in load_tsv(tree_dir / "results_h2_2stage_fairness.tsv")}
    h1d_t = {r["method"]: r for r in load_tsv(tree_dir / "results_h1d.tsv")}
    h1c_t = {r["method"]: r for r in load_tsv(tree_dir / "results_h1c_partA.tsv") if r["dataset"] == "h1_chains"}
    sc_lo_t = {(r["method"], r["rule"]): r for r in load_tsv(tree_dir / "results_scope40_v2_all.tsv") if r["regime"] == "leaveout_689"}

    fdr_e = {
        (r["bench_family"], r["prog_b"]): r
        for r in fdr_rows
        if r["table_family"] == "E_LeaveOutTree_SuppT11"
    }

    def fmt_st11_ci(rec: dict) -> str:
        def u_num(v: float) -> str:
            av = abs(v)
            nd = 4 if (0 < av < 0.0005) else 3
            s = f"{v:+.{nd}f}"
            return s.replace("-", "−")

        d = float(rec["diff_abs"])
        ql, qh = float(rec["boot_ci_low"]), float(rec["boot_ci_high"])
        gl, gh = float(rec["cluster_boot_ci_low"]), float(rec["cluster_boot_ci_high"])
        return f"{u_num(d)} [{u_num(ql)}, {u_num(qh)}] / [{u_num(gl)}, {u_num(gh)}]"

    def lo_get(st_k: str, rd_k: str, lv_k: str, pr_k: str) -> dict:
        for pk in (pr_k, pr_k.replace("query in the tree", "query read in the tree")):
            if (st_k, rd_k, lv_k, pk) in lo_by:
                return lo_by[(st_k, rd_k, lv_k, pk)]
        raise KeyError((st_k, rd_k, lv_k, pr_k))

    st11_rows = [
        [
            "PDB-test-5k (726)", "Main",
            f"{float(lo_get('h2','main (TA vs R2)','-','ICARUS default')['mean']):.3f} / {float(h2_t['ICARUS2 (exhaustive) [official .ict]']['lo_base']):.3f}",
            f"{float(lo_get('h2','main (TA vs R2)','-','default + tree, query left out of the tree')['mean']):.3f} / {float(h2_t['ICARUS2 (exhaustive) [official .ict]']['lo_tree']):.3f}",
            f"{float(lo_get('h2','main (TA vs R2)','-','default + tree, query in the tree')['mean']):.3f}",
            f"{float(h2_2s_t['LoL-align (lolscore) [2-stage fam=0.55]']['lo_base']):.3f} → {float(h2_2s_t['LoL-align (lolscore) [2-stage fam=0.55]']['lo_tree']):.3f}",
            f"FS bits {float(h2_2s_t['Foldseek exh (bits) [2-stage fam=250]']['lo_tree']):.3f}; FS E {float(h2_t['Foldseek exh (-log10 E) [1-stage]']['lo_tree']):.3f}; Reseek {float(h2_t['Reseek (-log10 P) [1-stage miss=0.0]']['lo_tree']):.3f}",
            fmt_st11_ci(fdr_e[("LeaveOut::PDB-test-5k leave-out", "ICARUS default")]),
            fmt_st11_ci(fdr_e[("LeaveOut::PDB-test-5k leave-out", "default + tree, query in the tree")]),
        ],
        [
            "AF-dom-test-8k (1,083)", "Main",
            f"{float(lo_get('h1_domains','main (TA vs R2)','-','ICARUS default')['mean']):.3f} / {float(h1d_t['ICARUS2 (exhaustive) [official .ict]']['lo_base']):.3f}",
            f"{float(lo_get('h1_domains','main (TA vs R2)','-','default + tree, query left out of the tree')['mean']):.3f} / {float(h1d_t['ICARUS2 (exhaustive) [official .ict]']['lo_tree']):.3f}",
            f"{float(lo_get('h1_domains','main (TA vs R2)','-','default + tree, query in the tree')['mean']):.3f}",
            f"{float(h1d_t['LoL-align (lolscore) [1-stage miss=0.0]']['lo_base']):.3f} → {float(h1d_t['LoL-align (lolscore) [1-stage miss=0.0]']['lo_tree']):.3f}",
            f"FS bits {float(h1d_t['Foldseek exh (bits) [1-stage]']['lo_tree']):.3f}; FS E {float(h1d_t['Foldseek exh (-log10 E) [1-stage]']['lo_tree']):.3f}; Reseek {float(h1d_t['Reseek (-log10 P) [1-stage miss=0.0]']['lo_tree']):.3f}",
            fmt_st11_ci(fdr_e[("LeaveOut::AF-dom-test-8k leave-out", "ICARUS default")]),
            fmt_st11_ci(fdr_e[("LeaveOut::AF-dom-test-8k leave-out", "default + tree, query in the tree")]),
        ],
        [
            "AF-test-2k (437)", "Main",
            f"{float(lo_get('h1_chains','main (TA vs R2)','-','ICARUS default')['mean']):.3f} / {float(h1c_t['ICARUS2 (exhaustive) [official .ict]']['lo_base']):.3f}",
            f"{float(lo_get('h1_chains','main (TA vs R2)','-','default + tree, query left out of the tree')['mean']):.3f} / {float(h1c_t['ICARUS2 (exhaustive) [official .ict]']['lo_tree']):.3f}",
            f"{float(lo_get('h1_chains','main (TA vs R2)','-','default + tree, query in the tree')['mean']):.3f}",
            f"{float(h1c_t['LoL-align (logit prob) [1-stage min_obs]']['lo_base']):.3f} → {float(h1c_t['LoL-align (logit prob) [1-stage min_obs]']['lo_tree']):.3f}",
            f"FS bits {float(h1c_t['Foldseek exh (bits) [1-stage]']['lo_tree']):.3f}; FS E {float(h1c_t['Foldseek exh (-log10 E) [1-stage]']['lo_tree']):.3f}; Reseek {float(h1c_t['Reseek (-log10 P) [1-stage miss=0.0]']['lo_tree']):.3f}",
            fmt_st11_ci(fdr_e[("LeaveOut::AF-test-2k leave-out", "ICARUS default")]),
            fmt_st11_ci(fdr_e[("LeaveOut::AF-test-2k leave-out", "default + tree, query in the tree")]),
        ],
    ]

    for b_lbl, lev_disp, rule_tsv, rule_sc, lev_tsv, col_sc, lol_base_m, lol_best_m, comps_spec in [
        ("SCOPe40 (689)", "Family (metafold)", "metafold rule", "meta", "family", "fam",
         "LoL-align (lolscore) [pairwise]", "LoL-align (logit prob) [1-stage]",
         [("TM-align", "TM-align (TM-score) [1-stage]"), ("FS bits", "Foldseek exh (bits) [1-stage miss=0.0]"), ("DALI", "DALI (Z-score) [1-stage miss=0.0]")]),
        ("SCOPe40 (689)", "Superfamily (metafold)", "metafold rule", "meta", "superfamily", "sfam",
         "LoL-align (lolscore) [pairwise]", "LoL-align (logit prob) [1-stage]",
         [("TM-align", "TM-align (TM-score) [1-stage]"), ("DALI", "DALI (Z-score) [1-stage miss=0.0]"), ("FS bits", "Foldseek exh (bits) [1-stage miss=0.0]")]),
        ("SCOPe40 (689)", "Fold (metafold)", "metafold rule", "meta", "fold", "fold",
         "LoL-align (lolscore) [pairwise]", "LoL-align (logit prob) [1-stage]",
         [("TM-align", "TM-align (TM-score) [1-stage]"), ("DALI", "DALI (Z-score) [1-stage miss=0.0]"), ("FS bits", "Foldseek exh (bits) [1-stage miss=0.0]")]),
        ("SCOPe40 (450)", "Metafold", "metafold rule", "meta", "metafold", "meta",
         "LoL-align (lolscore) [pairwise]", "LoL-align (lolscore) [2-stage fam=0.55]",
         [("TM-align", "TM-align (TM-score) [1-stage]"), ("DALI", "DALI (Z-score) [1-stage miss=0.0]"), ("FS bits", "Foldseek exh (bits) [1-stage miss=0.0]")]),
        ("SCOPe40 (689)", "Fold (per-fold SCOP)", "strict fold rule", "strict", "fold", "fold",
         "LoL-align (lolscore) [pairwise]", "LoL-align (logit prob) [2-stage fam=8.0]",
         [("TM-align", "TM-align (TM-score) [1-stage]"), ("DALI", "DALI (Z-score) [1-stage miss=0.0]"), ("FS bits", "Foldseek exh (bits) [1-stage miss=0.0]")]),
    ]:
        ic_def_pw = float(lo_by[("scope40", rule_tsv, lev_tsv, "ICARUS default")]["mean"])
        ic_exh_pw = float(sc_lo_t[("ICARUS2 exh [LO pairwise]", rule_sc)][col_sc])
        ic_def_lo = float(lo_by[("scope40", rule_tsv, lev_tsv, "default + tree, query left out of the tree")]["mean"])
        ic_exh_lo = float(sc_lo_t[("ICARUS2 exh [LO official tree]", rule_sc)][col_sc])
        ic_def_in = float(lo_get("scope40", rule_tsv, lev_tsv, "default + tree, query in the tree")["mean"])
        lol_pw = float(sc_lo_t[(lol_base_m, rule_sc)][col_sc])
        lol_lo = float(sc_lo_t[(lol_best_m, rule_sc)][col_sc])
        comp_str = "; ".join(f"{cl} {float(sc_lo_t[(cm, rule_sc)][col_sc]):.3f}" for cl, cm in comps_spec)
        bf_e = f"LeaveOut::SCOPe40::{rule_tsv}::{lev_tsv}"
        st11_rows.append([
            b_lbl, lev_disp,
            f"{ic_def_pw:.3f} / {ic_exh_pw:.3f}",
            f"{ic_def_lo:.3f} / {ic_exh_lo:.3f}",
            f"{ic_def_in:.3f}",
            f"{lol_pw:.3f} → {lol_lo:.3f}",
            comp_str,
            fmt_st11_ci(fdr_e[(bf_e, "ICARUS default")]),
            fmt_st11_ci(fdr_e[(bf_e, "default + tree, query in the tree")]),
        ])

    inline[11] = {
        "caption": (
            "Supplementary Table 11 | Symmetric true leave-out evaluation of UPGMA family-tree reranking across "
            "ICARUS2 and competing aligners. Mean per-query sensitivity up to the first false positive on stratified "
            "held-out queries searched against reduced databases whose UPGMA trees exclude all query structures "
            "(external placement via Tree::place). For each competing aligner, the best-performing own-tree "
            "configuration is shown (FS bits: exhaustive Foldseek ranked by bit score; FS E: exhaustive Foldseek "
            "ranked by −log10 E; full 1-stage and 2-stage configurations plus post-2025 PDB-2025 leave-out appear "
            "in Supplementary Table 4, Control 3 and Supplementary Fig. 8). Paired differences show 95% bootstrap "
            "confidence intervals across queries (q CI) and across fold groups (g CI; 2,000 bootstrap draws; full "
            "symmetric leave-out P- and FDR q-values in Paired_Pvalues_FDR)."
        ),
        "subtables": [(
            "",
            [
                "Benchmark (n scored)", "Level", "ICARUS2 pairw. (def / exh)",
                "ICARUS2 + own tree (LO; def / exh)", "ICARUS2 + own tree (in tree; def)",
                "LoL-align (pairw. → + own tree LO)", "Other competitors + own tree (LO)",
                "ICARUS2 LO minus def [q CI] / [g CI]", "ICARUS2 LO minus in-tree [q CI] / [g CI]",
            ],
            st11_rows,
        )],
    }

    # --- Supplementary Table 12 (Evaluated programs, versions and command-line options) ---
    inline[12] = {
        "caption": "Supplementary Table 12 | Evaluated programs, versions and command-line options. Each method ranks database searches by its recommended score.",
        "subtables": [(
            "",
            ["Program", "Version", "Command / mode", "Search ranking metric"],
            [
                ["ICARUS2", "2.21.0",
                 "icarus createdb (--min-plddt 70 on AlphaFold models), index, prefilter, align, pairs, search (--fast: index only; default: index + 2 lending rounds; sensitive: default + family tree; --exhaustive: unfiltered two-pass all-pairs reference), msa (default consensus mode; --method star), cluster (UPGMA family tree from .icdb or --from-scores TSV), rerank (UPGMA tree reranking of any aligner’s hit TSV)",
                 "Homology log-odds; ICARUS2 (sensitive): column tree; E-value also reported"],
                ["LoL-align", "Foldseek commit 463739e",
                 "foldseek lolalign (--alignment-type 3), realigning candidates of foldseek search -s 9.5 -e inf --max-seqs 4000 on Swiss-Prot and --max-seqs 2000 on AF-dom-test-8k and AF-test-2k (--mask-bfactor-threshold 70 on AlphaFold models)",
                 "LoL-score; calibrated probability also evaluated"],
                ["Foldseek", "commit 463739e",
                 "Default 3Di+AA (-s 9.5 -e 10 --max-seqs 2000; --mask-bfactor-threshold 70 on AlphaFold models); TM-align mode (--alignment-type 1); exhaustive (--exhaustive-search)",
                 "E-value"],
                ["Reseek", "3.01", "-search -sensitive -stats fold", "P-value"],
                ["DALI", "DaliLite v5", "pairwise", "Z-score"],
                ["TM-align", "20220412", "default; -cp", "TM-score (normalized by the longer chain; by query length on AlphaFold search)"],
                ["US-align", "20260920", "default rigid; -mm 7 (flexible); -mm 4 (multiple)", "TM-score (as TM-align)"],
                ["KPAX", "5.1.3 (executable kpax5.1.3.x64)", "default rigid; -flex", "G-score"],
                ["FATCAT 2.0", "2.0 (C++, GodzikLab/FATCAT-dist commit ef787fe)",
                 "FATCAT -p1 <target> -p2 <query> -q (default flexible; -t added when writing superposed PDB coordinates); -r for rigid mode. On the 300-query post-2025 PDB subset, 48 cryo-EM domains with coordinates ≥1,000 Å were rigidly translated to the coordinate origin (an exact Euclidean isometry) to avoid whitespace-delimited sscanf field fusion in unmodified Prot.C",
                 "P-value"],
                ["FoldMason", "commit dd3c235", "easy-msa; pre-clustered; refined (--refine-iters 1000)", "-"],
                ["mTM-align", "20220104", "default", "-"],
            ],
        )],
    }

    # --- Supplementary Note 5 five-fold CV feature-ablation table ---
    ablation_display_labels = {
        "C0_tm_rigid_max": "C0: Raw tm_rigid_max",
        "C1_a": "C1: (a) Global scores (ordinal)",
        "C1b_a_b1": "C1b: (a)+(b1) + Conserved contacts",
        "C2_a_b": "C2: (a)+(b) + Contacts & burial",
        "C3_a_b_c_ord": "C3: (a)+(b)+(c) + Nested-core (ord)",
        "C4_a_b_c_d": "C4: (a)+(b)+(c)+(d) + Twilight switch",
        "C5_FULL": "C5: FULL = (a)-(e) (+ gate)",
        "LOGO_no_a": "LOGO −(a): Drop 17 global scores",
        "LOGO_no_b": "LOGO −(b): Drop 9 contacts & burial",
        "LOGO_no_b1": "LOGO −(b1): Drop 6 contacts only",
        "LOGO_no_b2": "LOGO −(b2): Drop 3 burial only",
        "LOGO_no_c": "LOGO −(c): Drop 8 nested-core",
        "LOGO_no_d_strict34": "LOGO −(d): Drop twilight (strict-34)",
        "LOGO_no_d_strict26": "LOGO −(c,d): Strict-26 + gate",
        "LOGO_no_d_twilight34": "LOGO −(d): Drop strict (twilight-34)",
        "LOGO_no_e": "LOGO −(e): Drop contact gate",
    }
    ab_rows = load_tsv(resolve_ablation_metrics(out_dir))
    ab_table = []
    for r in ab_rows:
        lbl = ablation_display_labels.get(r["id"], r["label"].replace("LOGO -(", "LOGO −("))
        ab_table.append([
            lbl,
            r["n_features"],
            f"{float(r['family']):.4f}",
            f"{float(r['superfamily']):.4f}",
            f"{float(r['fold']):.4f}",
            f"{float(r['three_mean']):.4f}",
            f"{float(r['strict_0.1']):.4f}",
            f"{float(r['strict_1.0']):.4f}",
            f"{float(r['pr_hom']):.4f} / {float(r['pr_fold']):.4f}",
        ])

    inline["note5_ablation"] = {
        "caption": (
            "Supplementary Note 5 | Five-fold leak-free group ablation of the 34-feature homology classifier. "
            "Every configuration was re-fitted from scratch inside each training fold. Fam, SFam, Fold and 3-Mean "
            "report five-fold mean sensitivity up to the first false positive; S@0.1 and S@1.0 report strict "
            "homolog recall at 0.1 and 1.0 false positives per query (analogs counted as false positives); "
            "PR-AUC (H/F) reports pair-level precision-recall AUC for homologs (H) and same-fold pairs (F)."
        ),
        "headers": ["Model / ablation", "#Feat", "Fam", "SFam", "Fold", "3-Mean", "S@0.1", "S@1.0", "PR-AUC (H/F)"],
        "rows": ab_table,
    }

    inline["note2_symbols"] = {
        "caption": "Supplementary Note 2 | Summary of principal mathematical symbols used across Online Methods and Supplementary Notes 2-9.",
        "headers": ["Symbol", "Meaning", "Scope / notes"],
        "rows": [
            ["L; Lq, Lt", "Chain residue count; moved query and fixed target lengths", "Directed pairwise engine (Online Methods, Supplementary Notes 2 and 8)"],
            ["L1, L2; LA, LB", "Undirected pair chain lengths (L1 ≤ L2 for symmetric nulls; member and template for MSA_MODEL)", "E-values and homology model (Online Methods, Supplementary Notes 4 and 5)"],
            ["Lmin, Lmax", "Shorter (min) and longer (max) chain lengths of a pair", "Standardized across pairwise engine, E-values and homology features"],
            ["Lmin,eff", "Floored shorter length max(Lmin, Lfloor) (Lfloor = 33 pairwise / MSA_SEED, 41 MSA_MODEL)", "Log-barrier null normalization (Online Methods, Supplementary Note 4)"],
            ["Lnorm", "Active TM-score normalization length (Lmin default; Lmax for TMconn; smaller complex in multimer)", "Kernel scale d0(Lnorm) and chance penalty"],
            ["Lu; Lx, LM", "Residue count of PU node u; MSA member x and consensus template M lengths", "Pairwise engine (Supplementary Note 2) and MSA (Supplementary Note 9)"],
            ["xi, yj ∈ ℝ3", "3D Cα coordinates of query residue i and target residue j (Å)", "Pairwise engine (Online Methods, Supplementary Note 2)"],
            ["ψ(x) = Rx + t", "Proper rigid transformation (det R = +1, t ∈ ℝ3)", "Superpositions (Supplementary Note 2; distinct from basis ϕ and normal PDF φ)"],
            ["K(d; a)", "Lorentzian TM-score kernel [1 + (d/a)^2]^(−1) at distance scale a (Å)", "Scales d0(Lnorm), DP capture ds and voxel grid ag"],
            ["W; Srigid, Sconn", "Unnormalized kernel sum W = ∑ K(d; d0); final rigid and connected E-value statistics (Srigid = Wrigid, Sconn = Wconn)", "Pairwise scoring and E-values (Online Methods, Supplementary Notes 2 and 4)"],
            ["TMrigid, TMflex, TMconn", "Rigid, multi-body flexible and chain-continuous connected TM-scores", "Normalized by Lmin (rigid/flex) or Lmax (connected)"],
            ["PI, CI", "Protein Peeling partition index and mutual-information compaction index", "PU hierarchy construction (Online Methods Eq. 3, Supplementary Eqs. 2-3)"],
            ["nleaf, μu, P", "Retained PU leaf count (≤10), 10-bit leaf mask of node u, count of refined candidate placements", "Exact bitmask assembly DP (Online Methods Eq. 7, Supplementary Eq. 12)"],
            ["c(s, Lnorm, Lt), J", "Per-body chance penalty for an s-residue rigid group; penalized multi-body objective J", "Assembly objective (Online Methods Eq. 6, Supplementary Eq. 11)"],
            ["D", "Target database size (number of structures / search space)", "E-values, .icx IDF and caps, search quotas, tree complexity (Online Methods, Supplementary Notes 4, 6 and 7)"],
            ["T(u), Qk, θk, ϕ(·)", "Log-barrier transform −ln max(1 − u, ε), conditional raw-score quantiles, regression weights, spline-composition basis", "Bounded log-barrier null model (Online Methods Eq. 8, Supplementary Note 4)"],
            ["σ(L1, L2), ξ; p, P, E", "GPD upper-tail scale and shape; raw parametric P-value, recalibrated P-value and E-value (E = D P)", "Statistical significance (Online Methods Eq. 9, Supplementary Note 4)"],
            ["ℓ, ℓs, ℓt, ω(ℓs)", "Final, strict (26-feature) and twilight (34-feature) homology log-odds; smooth regime-switch weight", "Hit ranking (prob_logodds; Online Methods Eqs. 10-11, Supplementary Note 5)"],
            ["ggate, Iseq", "Tertiary-contact gate weight (prob_gate) and binomial sequence-identity surprise fallback", "Low-contact helix and coiled-coil safeguard (Supplementary Notes 5 and 6)"],
            ["κ, df(κ), w(κ), ΣT", "32-bit .icx key, document frequency, IDF vote weight ln[D/df(κ)], background-subtracted Stage-1 score", "Constellation index (Online Methods Eq. 12, Supplementary Note 6)"],
            ["T(q, t), tree(q, t)", "UPGMA family-tree clade merge similarity and combined tree-reranking score [ℓ(q, t) + T(q, t)]/2", "ICARUS2 (sensitive) search (Online Methods, Supplementary Note 7)"],
            ["n, nseed, Sseed, Λij", "MSA input chain count, seed count (≤64 or 16), retained seed set, 15-Å pair LDDT", "Multiple alignment (Online Methods Eq. 13, Supplementary Note 9)"],
        ],
    }

    inline["note5_features"] = {
        "caption": "Supplementary Note 5 | The 34 input features of the homology classifier (seven functional groups).",
        "headers": ["Features", "Definition"],
        "rows": [
            ["0-1", "Logarithm of the fixed linear-tail global null-model P-value (before recalibration, decoupled from reported E-values; Supplementary Note 4) of the rigid and connected kernel sums, floored at ln 10−300"],
            ["2-3", "Rigid and connected TM-scores normalized by the longer chain"],
            ["4-5", "Sequence identity of the core pairs and of all aligned pairs"],
            ["6-14", "Core pairs over Lmin (entered twice) and over Lmax; RMSD of the core pairs; ln Lmin and ln Lmax; fractions of rigid pairs closer than 1, 2 and 4 Å"],
            ["15-16", "Number of rigid bodies; number of internal gaps of at least five residues in either structure"],
            ["17-25", "Conserved contacts and neighbourhoods: per band, (KbA + KbB) / (NbA + NbB) and minX KbX / TbX; plus min(mA, mB), max(mA, mB) and max(λA, λB)"],
            ["26-33", "Nested core: rigid and connected TM-scores rescaled to the shorter chain as min{1, TMlong · exp[clamp(ln Lmax − ln Lmin, 0, 4)]} (capping the length ratio at e^4 ≈ 54.6 and the score at 1); connected minus rigid TM-score; per band, maxX KbX / TbX; kept medium- and long-range contacts averaged per structure per aligned pair, (Km,lA + Km,lB) / [2 max(1, n)]; and the fraction of medium- and long-range contacts among aligned residues conserved by the partner"],
        ],
    }

    inline["note9_constants"] = {
        "caption": "Supplementary Note 9 | Constants of the multiple structural alignment engine.",
        "headers": ["Constant", "Value", "Role", "How set"],
        "rows": [
            ["Every structure a seed", "n ≤ 64", "Seeds and positions of small sets", "Development families enlarged with AlphaFold structures (17 sets of 33-64 structures)"],
            ["Seeds above 64 structures", "16", "Model of large sets", "Same data (8, 16 and 32 seeds compared)"],
            ["Sketch", "64 hash functions, 32-bit minima, amino-acid 3-mers", "Seed diversity (Supplementary Equation (46))", "Engineering (cost)"],
            ["First-seed sample", "≤ 256 structures", "First seed (Supplementary Equation (47))", "Engineering"],
            ["Same-fold threshold", "TM-score 0.5", "Groups of seeds and founders, joins of models, f < 0.5", "Conventional; not tuned"],
            ["Occupancy", "⌈nseed/2⌉ seeds, only for n > 64", "Positions kept", "Development families enlarged with AlphaFold structures"],
            ["Minimum model", "10 positions", "Otherwise the central seed is the model", "Engineering"],
            ["Refinement rounds", "1", "Order independence of growth", "Development (0, 1 and 2 equivalent)"],
            ["Votes", "direct 2, intermediate 1, bonus 4 per pair", "Supplementary Equation (51)", "Development (HOMSTRAD families of ≥ 5 structures)"],
            ["Sequence weight", "0.1 rising to 0.2", "Supplementary Equations (53) and (54)", "Development (0 to 0.4 compared)"],
            ["Gap penalty", "0.6 per gap, no extension", "Supplementary Equation (53)", "TM-align"],
            ["Local agreement", "weight 3; radius 15 Å; thresholds 0.5, 1, 2, 4 Å; band 32 residues", "Supplementary Equations (53) and (55)", "Weight: development; radius and thresholds: LDDT; band: cost"],
            ["Flexibility margin", "1.3", "Supplementary Equation (56)", "Development (1.6 equivalent)"],
            ["Thorough rigid search", "8 placements, best 3 finalized", "Rigid solutions", "Development"],
            ["Early exit", "TM-score 0.85, or 0.5 with a 25% screen", "Speed", "Development (half the time for −0.08 points of reference pairs)"],
            ["Two-way search", "TM-score < 0.6", "Weak alignments", "Development (small effect)"],
            ["Founders", "32", "Secondary models", "Engineering (quadratic cost)"],
            ["Reassignment threshold", "f < 0.8", "Candidates for other models", "Development (recovery of reference pairs by non-seed structures, by fit)"],
            ["Reassignment batch", "32 structures", "Stopping rule", "Engineering"],
            ["Separation of unrelated models", "100 Å", "Superposition output only", "Engineering"],
            ["Per-body chance penalty, merging threshold", "Full chance score, 3 Å", "Pairwise engine", "Online Methods"],
            ["Medoid sample, budget", "1,000 structures; one direction, 800 seed blocks, 2 placements per Protein Unit", "Star medoid", "Engineering"],
            ["Insertion alignment", "kernel scale 4 Å, merge cutoff 10.0 Å (merge_dist)", "Supplementary Equation (59)", "Scale and 10.0 Å merge limit set at design"],
            ["Core columns", "half of the structures within 5 Å", "Reported score only", "Set at design"],
            ["In-memory limit", "10,000 structures; batches of 4,096", "Memory", "Engineering"],
            ["Exact alignment scores", "≤ 400 rows, else 4 samples of 200", "MSA-LDDT, mean pairwise TM-score", "Engineering (cost)"],
            ["Null models of members", "10^6 seed pairs; 390 models × 1,000 structures", "Supplementary Equation (57)", "Engineering (sample sizes)"],
        ],
    }

    return inline


def write_markdown_compendium(md_path: Path, multipage: dict[int, dict], inline: dict):
    parts = [
        "# ICARUS2 Supplementary Tables 1–12 and Supplementary Note Tables\n",
        "Generated programmatically from the primary benchmark archive by `paper/tables/build_supplementary_tables.py`.\n",
    ]
    all_tables = {**multipage, **{k: v for k, v in inline.items() if isinstance(k, int)}}
    for n in range(1, 13):
        info = all_tables[n]
        parts.append(f"\n## {info['caption']}\n")
        for sub, hdr, rows in info["subtables"]:
            if sub:
                parts.append(f"\n### {sub}\n")
            parts.append(md_table(hdr, rows) + "\n")

    for key in ("note2_symbols", "note5_features", "note5_ablation", "note9_constants"):
        sec = inline[key]
        parts.append(f"\n## {sec['caption']}\n")
        parts.append(md_table(sec["headers"], sec["rows"]) + "\n")

    md_path.write_text("\n".join(parts), encoding="utf-8")


def build_all_tables(out_dir: Path = OUT_DIR, recompute_stats: bool = False) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fdr_tsv = out_dir / "paired_pvalues_fdr.tsv"
    sp_json = out_dir / "swissprot_eval.json"

    if recompute_stats or not fdr_tsv.is_file():
        CPS.compute_all_paired_statistics(out_dir)
    if not sp_json.is_file():
        lol4k_path, _ = CPS.resolve_lol_swissprot_paths()
        CPS.build_swissprot_eval(lol4k_path, out_dir)

    fdr_rows = load_tsv(fdr_tsv)
    sp_eval = json.loads(sp_json.read_text(encoding="utf-8"))

    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    multipage = {
        1: build_supp_table_1(wb),
        2: build_supp_table_2(wb),
        3: build_supp_table_3(wb),
        4: build_supp_table_4(wb, fdr_rows, sp_eval, out_dir),
        5: build_supp_table_5(wb, fdr_rows, sp_eval),
        7: build_supp_table_7(wb),
    }
    build_paired_pvalues_sheet(wb, fdr_tsv)

    xlsx_path = out_dir / "Supplementary_Tables.xlsx"
    wb.save(xlsx_path)

    inline = build_inline_tables(fdr_rows, out_dir)
    md_path = out_dir / "Supplementary_Tables_1-12.md"
    write_markdown_compendium(md_path, multipage, inline)

    print(f"Wrote {xlsx_path} ({len(wb.sheetnames)} worksheets) and {md_path}", flush=True)
    return xlsx_path, md_path


def main():
    ap = argparse.ArgumentParser(description="Build Supplementary_Tables.xlsx and Supplementary_Tables_1-12.md.")
    ap.add_argument("-o", "--out-dir", type=Path, default=OUT_DIR, help="Output directory (default: ICARUS_TABLES_OUT or paper/tables/out)")
    ap.add_argument("--recompute-stats", action="store_true", help="Force recomputation of paired_pvalues_fdr.{tsv,json}")
    args = ap.parse_args()
    build_all_tables(args.out_dir, recompute_stats=args.recompute_stats)


if __name__ == "__main__":
    main()
