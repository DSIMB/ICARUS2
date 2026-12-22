#!/usr/bin/env python3
"""Scores of one alignment of a family for the final evaluation: the same
reader, row mapping and failure rule for every tool.

Residues are those of the family's PDB files: atoms named ' CA ' (a calcium
ion is 'CA  '), first model, the first alternate location met per residue,
in file order. A FASTA row is mapped to its structure by position when it
holds as many letters as the structure has residues (letters that differ are
counted, not fatal); otherwise by sequence, and the row is counted in
rows_not_seq. A structure without a row (rows_missing), a row that is no
structure (rows_extra) and residues left unmapped (unmatched) are reported;
the missing residues count as unaligned. With --json (ICARUS msa JSON) the
columns are the cells ICARUS decided, which is the only faithful reading when
a row is out of sequence order; fasta_same then tells whether the FASTA read
by position gives the same columns.

Columns printed (TSV, one line):
  status  msa_lddt  sp  sp_rev  sp_rev_core  tc  tc_exact  columns
  rows_missing  rows_extra  rows_not_seq  letters_diff  unmatched  fasta_same
- msa_lddt: FoldMason's msa2lddt definition (benchmark/msa/score.py), over
  every structure of the family.
- sp: reference residue pairs found (%).
- sp_rev: precision (%). Reference alignment (<family>_msa.fasta): pairs of
  the alignment that the reference holds, over all its pairs. Reference
  columns (<family>_ref.json, SISYPHUS core, complete columns): over the
  pairs the reference can judge, those with at least one core residue;
  sp_rev_core: over the pairs of two core residues (NA for a FASTA reference).
- tc: reference columns (two residues or more) whose residues all share one
  column of the alignment (%); tc_exact: the alignment's column is exactly
  the reference column.
- status: ok, or the reason for a failure given with --failed (every score
  is then 0: a tool that gives no alignment aligned nothing).

usage: final_score.py FAMILY_DIR ALIGNMENT.fasta [--json MSA.json]
       final_score.py FAMILY_DIR --failed REASON
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'benchmark' / 'msa'))
from score import msa_lddt, pairs, read_fasta, seq_map  # noqa: E402

LETTER = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F',
    'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V', 'MSE': 'M',
    'SEC': 'U', 'PYL': 'O', 'ASX': 'B', 'GLX': 'Z',
}
FIELDS = ('status msa_lddt sp sp_rev sp_rev_core tc tc_exact columns rows_missing rows_extra '
          'rows_not_seq letters_diff unmatched fasta_same').split()


def read_ca(path):
    """C-alpha residues in file order: letters, coordinates, and per residue
    (record, chain, number + insertion code, name, alternate location)."""
    seq, xyz, info, seen = [], [], [], set()
    for line in open(path):
        if line.startswith('ENDMDL'):
            break
        if not line.startswith(('ATOM', 'HETATM')) or line[12:16] != ' CA ':
            continue
        key = (line[21], line[22:27])
        if key in seen:
            continue
        seen.add(key)
        seq.append(LETTER.get(line[17:20].strip(), 'X'))
        xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        info.append((line[:6].strip(), line[21], line[22:27].strip(), line[17:20].strip(), line[16]))
    return ''.join(seq), np.array(xyz).reshape(-1, 3), info


def fasta_columns(rows, names, seqs):
    """Columns of (row, residue) cells from aligned FASTA rows, with the
    counts of what did not map."""
    c = dict(rows_missing=0, rows_extra=sum(k not in names for k in rows), rows_not_seq=0, letters_diff=0, unmatched=0)
    lengths = {len(v) for k, v in rows.items() if k in names}
    if len(lengths) > 1:
        raise ValueError(f'rows of unequal length {sorted(lengths)}')
    ncol = lengths.pop() if lengths else 0
    cols = [[] for _ in range(ncol)]
    for r, name in enumerate(names):
        row = rows.get(name)
        if row is None:
            c['rows_missing'] += 1
            continue
        res = ''.join(ch for ch in row if ch not in '-.').upper()
        if len(res) == len(seqs[r]):
            m = list(range(len(res)))
            c['letters_diff'] += sum(a != b for a, b in zip(res, seqs[r]))
        else:
            m = seq_map(res, seqs[r])
            c['rows_not_seq'] += 1
        k = 0
        for col, ch in enumerate(row):
            if ch in '-.':
                continue
            if m[k] is None:
                c['unmatched'] += 1
            else:
                cols[col].append((r, m[k]))
            k += 1
    return cols, c


def json_columns(doc, names, seqs):
    """Columns of an ICARUS msa JSON document (cells: row, position from 1 in
    the sequence ICARUS read), with the counts of what did not map."""
    rows = {r['name']: r for r in doc['rows']}
    c = dict(rows_missing=sum(n not in rows for n in names), rows_extra=sum(n not in names for n in rows),
             rows_not_seq=0, letters_diff=0, unmatched=0)
    row_of, maps = {}, {}
    for r, name in enumerate(names):
        if name not in rows:
            continue
        seq = rows[name]['sequence']
        row_of[rows[name]['row']] = r
        if len(seq) == len(seqs[r]):
            maps[rows[name]['row']] = list(range(len(seq)))
            c['letters_diff'] += sum(a != b for a, b in zip(seq, seqs[r]))
        else:
            maps[rows[name]['row']] = seq_map(seq, seqs[r])
            c['rows_not_seq'] += 1
    cols = []
    for col in doc['columns']:
        cells = []
        for k, pos in col['cells']:
            i = maps[k][pos - 1] if k in maps else None
            if i is None:
                c['unmatched'] += 1
            else:
                cells.append((row_of[k], i))
        cols.append(cells)
    return cols, c


def reference(fam, names, seqs):
    """('fasta' | 'columns', reference columns, what did not map)."""
    ref = sorted(fam.glob('*_ref.json'))
    if ref:
        doc = json.load(open(ref[0]))
        assert doc['names'] == names, 'reference rows are not the PDB files'
        cols = [[tuple(c) for c in col] for col in doc['columns']]
        assert all(i < len(seqs[r]) for col in cols for r, i in col), 'reference cell out of the structure'
        return 'columns', cols, {}
    cols, c = fasta_columns(read_fasta(next(fam.glob('*_msa.fasta'))), names, seqs)
    return 'fasta', cols, c


def score(kind, ref_cols, cols, xyz):
    ref_cols = [c for c in ref_cols if len(c) > 1]
    ref_pairs = pairs(ref_cols)
    col_of = {c: k for k, col in enumerate(cols) for c in col}
    hit = sum(1 for a, b in ref_pairs if a in col_of and col_of[a] == col_of.get(b, -1))
    out = {'msa_lddt': msa_lddt(xyz, cols), 'sp': 100 * hit / len(ref_pairs) if ref_pairs else float('nan')}
    if kind == 'fasta':
        n = sum(len(c) * (len(c) - 1) // 2 for c in cols)
        out['sp_rev'] = 100 * hit / n if n else 0.0
        out['sp_rev_core'] = float('nan')
    else:
        core = {c for col in ref_cols for c in col}
        judged = both = 0
        for col in cols:
            k = sum(c in core for c in col)
            both += k * (k - 1) // 2
            judged += k * (k - 1) // 2 + k * (len(col) - k)
        out['sp_rev'] = 100 * hit / judged if judged else 0.0
        out['sp_rev_core'] = 100 * hit / both if both else 0.0
    whole = sum(1 for col in ref_cols if all(c in col_of for c in col) and len({col_of[c] for c in col}) == 1)
    exact = {frozenset(c) for c in cols if len(c) > 1}
    out['tc'] = 100 * whole / len(ref_cols) if ref_cols else float('nan')
    out['tc_exact'] = 100 * sum(frozenset(c) in exact for c in ref_cols) / len(ref_cols) if ref_cols else float('nan')
    out['columns'] = sum(1 for c in cols if c)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('family')
    ap.add_argument('alignment', nargs='?')
    ap.add_argument('--json')
    ap.add_argument('--failed')
    a = ap.parse_args()
    out = dict.fromkeys(FIELDS, 0)
    out['sp_rev_core'] = out['fasta_same'] = 'NA'
    if a.failed:
        out['status'] = a.failed
        print('\t'.join(str(out[k]) for k in FIELDS))
        return
    fam = Path(a.family)
    pdbs = sorted((fam / 'pdbs').glob('*.pdb'))
    names = [p.stem for p in pdbs]
    data = [read_ca(p) for p in pdbs]
    seqs, xyz = [x[0] for x in data], [x[1] for x in data]
    kind, ref_cols, _ = reference(fam, names, seqs)
    try:
        cols, c = fasta_columns(read_fasta(a.alignment), names, seqs)
        if a.json:
            jcols, c = json_columns(json.load(open(a.json)), names, seqs)
            same = {frozenset(x) for x in cols if x} == {frozenset(x) for x in jcols if x}
            cols, out['fasta_same'] = jcols, int(same)
    except Exception as e:  # an output that cannot be read is a failure of the tool
        out['status'] = 'unreadable: ' + str(e).replace('\t', ' ').replace('\n', ' ')[:80]
        print('\t'.join(str(out[k]) for k in FIELDS))
        return
    out.update(c)
    for k, v in score(kind, ref_cols, cols, xyz).items():
        out[k] = 'NA' if isinstance(v, float) and v != v else f'{v:.6f}' if k == 'msa_lddt' else f'{v:.2f}' if isinstance(v, float) else v
    out['status'] = 'ok'
    print('\t'.join(str(out[k]) for k in FIELDS))


if __name__ == '__main__':
    main()
