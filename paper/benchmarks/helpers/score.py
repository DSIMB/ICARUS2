#!/usr/bin/env python3
"""Score multiple structure alignments of a family against its reference.

Every alignment is reduced to columns of (row, residue) cells, residues being
indices into the C-alpha residues of the family's PDB files (FASTA rows are
matched to them by sequence; ICARUS JSON cells by position in the sequence
ICARUS read). Scores:

- msa_lddt: MSA-LDDT as FoldMason's msa2lddt computes it (default options):
  for every ordered pair of rows (a, b), the LDDT of each residue of a aligned
  to b (C-alpha, 15 A inclusion radius in a, thresholds 0.5, 1, 2, 4 A,
  normalised by all the neighbours of the residue in a); per column the mean
  of the non-zero residue scores, combined with the column's occupancy by a
  harmonic mean; the mean over all columns.
- sp_fwd: residue pairs of the reference alignment found in the alignment (%);
  sp_rev: residue pairs of the alignment found in the reference (%);
  tc: reference columns (two or more residues) found as such (%).
- columns, and the residues that could not be matched to the structures.

usage: score.py FAMILY_DIR ALIGNMENT [ALIGNMENT...]
  FAMILY_DIR: pdbs/*.pdb and <family>_msa.fasta (prepare_homstrad.sh layout)
  ALIGNMENT: FASTA (rows named after the PDB files) or ICARUS msa JSON
Prints one TSV line per alignment: file, then the scores.
"""
import difflib
import json
import sys
from pathlib import Path

import numpy as np

THREE = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F',
    'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V', 'MSE': 'M',
    'SEC': 'U', 'PYL': 'O', 'ASX': 'B', 'GLX': 'Z',
}
RADIUS = 15.0
THRESHOLDS = (0.5, 1.0, 2.0, 4.0)


def read_pdb(path):
    """C-alpha residues in file order: one-letter sequence and coordinates."""
    seq, xyz, seen = [], [], set()
    for line in open(path):
        if not line.startswith(('ATOM', 'HETATM')) or line[12:16].strip() != 'CA':
            continue
        key = (line[21], line[22:27])
        if key in seen or line[16] not in ' A':
            continue
        seen.add(key)
        seq.append(THREE.get(line[17:20].strip(), 'X'))
        xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return ''.join(seq), np.array(xyz)


def read_fasta(path):
    rows, name = {}, None
    for line in open(path):
        line = line.rstrip('\n')
        if line.startswith('>'):
            name = line[1:].split()[0]
            rows[name] = []
        elif name is not None:
            rows[name].append(line.strip())
    return {k: ''.join(v) for k, v in rows.items()}


def seq_map(seq, ref):
    """Index in `ref` of each residue of `seq` (None when unmatched)."""
    if seq == ref:
        return list(range(len(seq)))
    out = [None] * len(seq)
    sm = difflib.SequenceMatcher(None, seq, ref, autojunk=False)
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            out[a + k] = b + k
    return out


def fasta_columns(rows, names, seqs):
    """Columns of (row, residue) cells from aligned FASTA rows."""
    ncol = len(next(iter(rows.values())))
    cols = [[] for _ in range(ncol)]
    unmatched = 0
    for r, name in enumerate(names):
        row = rows.get(name)
        if row is None:
            continue
        assert len(row) == ncol, f'{name}: row length {len(row)} != {ncol}'
        res = [c for c in row if c not in '-.']
        m = seq_map(''.join(res).upper(), seqs[r])
        k = 0
        for c, ch in enumerate(row):
            if ch in '-.':
                continue
            if m[k] is None:
                unmatched += 1
            else:
                cols[c].append((r, m[k]))
            k += 1
    return cols, unmatched


def icarus_columns(doc, names, seqs):
    """Columns of an ICARUS msa JSON document (icarus-msa/1)."""
    row_of, maps = {}, {}
    for row in doc['rows']:
        if row['name'] in names:
            r = names.index(row['name'])
            row_of[row['row']] = r
            maps[row['row']] = seq_map(row['sequence'], seqs[r])
    cols, unmatched = [], 0
    for col in doc['columns']:
        cells = []
        for k, pos in col['cells']:
            i = maps[k][pos - 1] if k in maps else None
            if i is None:
                unmatched += 1
            else:
                cells.append((row_of[k], i))
        cols.append(cells)
    return cols, unmatched


def msa_lddt(xyz, cols):
    n = len(xyz)
    ncol = len(cols)
    d = [np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1) for x in xyz]
    near = [(dd < RADIUS) & ~np.eye(len(dd), dtype=bool) for dd in d]
    norm = [nb.sum(axis=1) for nb in near]
    # residue of each row in each column (-1: gap)
    res = np.full((n, ncol), -1, dtype=int)
    for c, cells in enumerate(cols):
        for r, i in cells:
            res[r, c] = i
    s = np.zeros(ncol)
    cnt = np.zeros(ncol, dtype=int)
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            cc = np.nonzero((res[a] >= 0) & (res[b] >= 0))[0]
            if len(cc) == 0:
                continue
            ia, ib = res[a, cc], res[b, cc]
            da = d[a][np.ix_(ia, ia)]
            db = d[b][np.ix_(ib, ib)]
            m = near[a][np.ix_(ia, ia)]
            diff = np.abs(da - db)
            sc = sum((diff < t).astype(float) for t in THRESHOLDS) * 0.25
            num = (sc * m).sum(axis=1)
            nn = norm[a][ia]
            lddt = np.where(nn > 0, num / np.maximum(nn, 1), 0.0)
            ok = lddt != 0
            np.add.at(s, cc[ok], lddt[ok])
            np.add.at(cnt, cc[ok], 1)
    total = 0.0
    for c, cells in enumerate(cols):
        if cnt[c] > 0:
            sc = s[c] / cnt[c]
            occ = len(cells) / n
            total += 2 * sc * occ / (sc + occ)
    return total / ncol if ncol else 0.0


def pairs(cols):
    out = set()
    for cells in cols:
        cells = sorted(cells)
        for x in range(len(cells)):
            for y in range(x + 1, len(cells)):
                out.add((cells[x], cells[y]))
    return out


def main():
    fam = Path(sys.argv[1])
    pdbs = sorted((fam / 'pdbs').glob('*.pdb'))
    names = [p.stem for p in pdbs]
    data = [read_pdb(p) for p in pdbs]
    seqs = [x[0] for x in data]
    xyz = [x[1] for x in data]
    refs = list(fam.glob('*_msa.fasta'))
    ref_cols = fasta_columns(read_fasta(refs[0]), names, seqs)[0] if refs else None
    ref_pairs = pairs(ref_cols) if ref_cols else set()
    ref_sets = {frozenset(c) for c in ref_cols if len(c) > 1} if ref_cols else set()
    for aln in sys.argv[2:]:
        p = Path(aln)
        try:
            if p.suffix == '.json':
                cols, unm = icarus_columns(json.load(open(p)), names, seqs)
            else:
                cols, unm = fasta_columns(read_fasta(p), names, seqs)
        except Exception as e:  # a tool's output that cannot be read
            print(f'{aln}\tERROR\t{e}', flush=True)
            continue
        lddt = msa_lddt(xyz, cols)
        tp = pairs(cols)
        hit = len(tp & ref_pairs)
        sp_fwd = 100 * hit / len(ref_pairs) if ref_pairs else float('nan')
        sp_rev = 100 * hit / len(tp) if tp and ref_pairs else float('nan')
        test_sets = {frozenset(c) for c in cols if len(c) > 1}
        tc = 100 * len(ref_sets & test_sets) / len(ref_sets) if ref_sets else float('nan')
        print(f'{aln}\t{lddt:.6f}\t{sp_fwd:.2f}\t{sp_rev:.2f}\t{tc:.2f}\t{len(cols)}\t{unm}', flush=True)


if __name__ == '__main__':
    main()
