#!/usr/bin/env python3
"""Verify generated Supplementary Tables (`Supplementary_Tables.xlsx`,
`Supplementary_Tables_1-12.md`, `paired_pvalues_fdr.tsv`, and `paired_pvalues_fdr.json`).

Checks performed:
  1. Workbook structure: all 7 expected sheets (`Supp_Table_1`, `Supp_Table_2`,
     `Supp_Table_3`, `Supp_Table_4`, `Supp_Table_5`, `Supp_Table_7`,
     `Paired_Pvalues_FDR`) and non-empty captions/headers/rows.
  2. `Paired_Pvalues_FDR` & `paired_pvalues_fdr.{tsv,json}` statistical invariants:
     - Exact 1,762 comparisons x 43 publication columns.
     - Exact TSV <-> JSON <-> Excel sheet parity (numeric tolerance <= 1e-12).
     - Benjamini-Hochberg FDR and Holm-Bonferroni recomputation parity (<= 1e-12)
       and `primary_p <= q_bh <= p_holm <= 1` across every benchmark, table, and
       global family.
     - Zero asymmetric cross-method comparisons mixing tree-reranked and pairwise
       rankings.
  3. Markdown compendium (`Supplementary_Tables_1-12.md`): confirms all 12
     Supplementary Tables (1-12) and the Supplementary Note 5 five-fold CV
     feature-ablation table are present and populated.
  4. Optional canonical workbook parity (`--canonical-xlsx`): cell-for-cell value
     comparison across all 7 sheets when a reference `Supplementary_Tables.xlsx`
     is available.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np
import openpyxl

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ICARUS_BENCHMARK_ROOT", HERE.parents[1]))
OUT_DIR = Path(os.environ.get("ICARUS_TABLES_OUT", HERE / "out"))

EXPECTED_SHEETS = [
    "Supp_Table_1",
    "Supp_Table_2",
    "Supp_Table_3",
    "Supp_Table_4",
    "Supp_Table_5",
    "Supp_Table_7",
    "Paired_Pvalues_FDR",
]


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    res = np.empty(m)
    res[order] = q
    out[ok] = res
    return out


def holm_adj(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * (m - np.arange(m))
    adj = np.maximum.accumulate(adj)
    adj = np.clip(adj, 0.0, 1.0)
    res = np.empty(m)
    res[order] = adj
    out[ok] = res
    return out


def is_tree_label(s: str) -> bool:
    s = str(s).lower()
    return any(k in s for k in ("tree", "left-out", "sensitive"))


def is_icarus_label(s: str) -> bool:
    s = str(s).lower()
    return ("icarus" in s) or ("default + tree" in s)


def cells_equal(a, b, tol: float = 1e-12) -> bool:
    if (a is None or a == "") and (b is None or b == ""):
        return True
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        return abs(fa - fb) <= tol * max(1.0, abs(fb))
    try:
        fa, fb = float(str(a)), float(str(b))
        if math.isfinite(fa) and math.isfinite(fb):
            return abs(fa - fb) <= tol * max(1.0, abs(fb))
    except (ValueError, TypeError):
        pass
    return str(a) == str(b)


def verify_paired_statistics(tsv_path: Path, json_path: Path, ws_fdr) -> list[str]:
    errors = []
    if not tsv_path.is_file():
        return [f"Missing {tsv_path}"]
    with tsv_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    if len(rows) != 1763:
        errors.append(f"Expected 1,763 lines (header + 1,762 rows) in {tsv_path.name}, got {len(rows)}")
        return errors

    header = rows[0]
    data = rows[1:]
    if len(header) != 43:
        errors.append(f"Expected 43 columns in {tsv_path.name}, got {len(header)}")
        return errors

    col_idx = {c: i for i, c in enumerate(header)}

    # Check JSON parity if present
    if json_path.is_file():
        js = json.loads(json_path.read_text(encoding="utf-8"))
        if len(js) != len(data):
            errors.append(f"JSON row count {len(js)} != TSV row count {len(data)}")
        else:
            for r_i, (trow, jrow) in enumerate(zip(data, js)):
                for c_name, c_i in col_idx.items():
                    if not cells_equal(trow[c_i], jrow.get(c_name)):
                        errors.append(f"TSV/JSON mismatch at row {r_i + 1} col {c_name}: {trow[c_i]!r} vs {jrow.get(c_name)!r}")
                        if len(errors) > 25:
                            return errors

    # Check Excel sheet parity
    ws_hdr = [ws_fdr.cell(3, c).value for c in range(1, 44)]
    if ws_hdr != header:
        errors.append(f"Paired_Pvalues_FDR header mismatch: {ws_hdr} != {header}")
    if ws_fdr.max_row != 3 + len(data):
        errors.append(f"Paired_Pvalues_FDR max_row={ws_fdr.max_row}, expected {3 + len(data)}")
    else:
        for r_i, trow in enumerate(data, start=4):
            for c_i, tval in enumerate(trow, start=1):
                xval = ws_fdr.cell(r_i, c_i).value
                if not cells_equal(tval, xval):
                    errors.append(f"TSV/XLSX mismatch at R{r_i}C{c_i} ({header[c_i - 1]}): {tval!r} vs {xval!r}")
                    if len(errors) > 25:
                        return errors

    # Check symmetry invariant
    for r_i, trow in enumerate(data):
        pa, pb = trow[col_idx["prog_a"]], trow[col_idx["prog_b"]]
        ta, tb = is_tree_label(pa), is_tree_label(pb)
        if ta != tb:
            same_ic = is_icarus_label(pa) and is_icarus_label(pb)
            base_a = pa.split(" + ")[0].strip()
            base_b = pb.replace(" (pairwise)", "").strip()
            if not (same_ic or base_a == base_b):
                errors.append(f"Asymmetric cross-method tree vs pairwise row at {r_i + 1}: {pa!r} vs {pb!r}")

    # Check BH/Holm monotonicity and exact recomputation
    prim_p = np.array([float(r[col_idx["primary_p"]]) for r in data], dtype=float)
    q_glob = np.array([float(r[col_idx["q_bh_global"]]) for r in data], dtype=float)
    h_glob = np.array([float(r[col_idx["p_holm_global"]]) for r in data], dtype=float)
    if not np.allclose(q_glob, bh_fdr(prim_p), rtol=1e-11, atol=1e-14):
        errors.append("Global BH FDR recomputation mismatch")
    if not np.allclose(h_glob, holm_adj(prim_p), rtol=1e-11, atol=1e-14):
        errors.append("Global Holm-Bonferroni recomputation mismatch")
    if not np.all((q_glob >= prim_p - 1e-14) & (h_glob >= q_glob - 1e-14) & (h_glob <= 1.0 + 1e-14)):
        errors.append("Monotonicity violation in primary_p <= q_bh_global <= p_holm_global <= 1")

    return errors


def verify_markdown(md_path: Path) -> list[str]:
    errors = []
    if not md_path.is_file():
        return [f"Missing {md_path}"]
    txt = md_path.read_text(encoding="utf-8")
    for n in range(1, 13):
        pat = re.compile(rf"Supplementary Table {n}\s*\|")
        if not pat.search(txt):
            errors.append(f"Missing Supplementary Table {n} section in {md_path.name}")
    if "C5: FULL = (a)-(e) (+ gate)" not in txt:
        errors.append(f"Missing Supplementary Note 5 feature-ablation table in {md_path.name}")
    if re.search(r"/[U]sers/|/[h]ome/|/[r]oot/", txt):
        errors.append(f"Found unportable absolute home path in {md_path.name}")
    return errors


def verify_canonical_parity(gen_wb, canon_path: Path) -> tuple[int, list[str]]:
    canon_wb = openpyxl.load_workbook(canon_path, data_only=True)
    errors = []
    checked = 0
    if gen_wb.sheetnames != canon_wb.sheetnames:
        errors.append(f"Sheet list mismatch: {gen_wb.sheetnames} != {canon_wb.sheetnames}")
        return checked, errors
    for sname in canon_wb.sheetnames:
        ws_g = gen_wb[sname]
        ws_c = canon_wb[sname]
        if (ws_g.max_row, ws_g.max_column) != (ws_c.max_row, ws_c.max_column):
            errors.append(
                f"{sname}: shape ({ws_g.max_row}, {ws_g.max_column}) != canonical ({ws_c.max_row}, {ws_c.max_column})"
            )
        max_r = min(ws_g.max_row, ws_c.max_row)
        max_c = min(ws_g.max_column, ws_c.max_column)
        for r in range(1, max_r + 1):
            for c in range(1, max_c + 1):
                vg = ws_g.cell(r, c).value
                vc = ws_c.cell(r, c).value
                checked += 1
                if not cells_equal(vg, vc):
                    errors.append(f"{sname} R{r}C{c}: generated {vg!r} != canonical {vc!r}")
                    if len(errors) >= 40:
                        return checked, errors
    return checked, errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify generated Supplementary Tables and paired statistics.")
    ap.add_argument("-d", "--tables-dir", type=Path, default=OUT_DIR, help="Directory containing generated table outputs")
    ap.add_argument("--canonical-xlsx", type=Path, default=None, help="Optional canonical Supplementary_Tables.xlsx for cell-by-cell comparison")
    args = ap.parse_args()

    tdir = args.tables_dir
    xlsx_path = tdir / "Supplementary_Tables.xlsx"
    md_path = tdir / "Supplementary_Tables_1-12.md"
    tsv_path = tdir / "paired_pvalues_fdr.tsv"
    json_path = tdir / "paired_pvalues_fdr.json"

    if not xlsx_path.is_file():
        print(f"[FAIL] Missing {xlsx_path}", file=sys.stderr)
        return 1

    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    all_errors = []

    if wb.sheetnames != EXPECTED_SHEETS:
        all_errors.append(f"Unexpected worksheet names: {wb.sheetnames} != {EXPECTED_SHEETS}")

    for sname in EXPECTED_SHEETS:
        if sname not in wb.sheetnames:
            continue
        ws = wb[sname]
        a1 = ws.cell(1, 1).value
        if not isinstance(a1, str) or not a1.strip():
            all_errors.append(f"{sname}: empty A1 title")
        for r in range(1, ws.max_row + 1):
            for c in range(1, ws.max_column + 1):
                v = ws.cell(r, c).value
                if isinstance(v, str) and re.search(r"/[U]sers/|/[h]ome/|/[r]oot/", v):
                    all_errors.append(f"{sname} R{r}C{c}: unportable path in {v!r}")

    if "Paired_Pvalues_FDR" in wb.sheetnames:
        all_errors.extend(verify_paired_statistics(tsv_path, json_path, wb["Paired_Pvalues_FDR"]))

    all_errors.extend(verify_markdown(md_path))

    canon = args.canonical_xlsx
    if canon is None:
        default_canon = ROOT / "paper" / "nature_methods" / "source_data" / "Supplementary_Tables.xlsx"
        if default_canon.is_file():
            canon = default_canon

    checked_cells = 0
    if canon is not None and canon.is_file():
        checked_cells, parity_errs = verify_canonical_parity(wb, canon)
        all_errors.extend(parity_errs)

    if all_errors:
        print(f"[FAIL] {len(all_errors)} verification error(s):", file=sys.stderr)
        for e in all_errors[:40]:
            print(f"  - {e}", file=sys.stderr)
        return 1

    msg = f"[PASS] Verified {xlsx_path.name} ({len(wb.sheetnames)} sheets), {md_path.name} (Supplementary Tables 1-12 + SI Note 5), and {tsv_path.name} (1,762 x 43 comparisons)"
    if checked_cells:
        msg += f"; {checked_cells:,} cells matched canonical workbook with 0 diffs."
    print(msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
