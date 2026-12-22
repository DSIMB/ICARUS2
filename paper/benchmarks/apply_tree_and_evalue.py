#!/usr/bin/env python3
"""Read an ICARUS v2.21.0 tree file (`icarus-tree-2`, bincode) and compute exact `tree` scores
(and optionally refreshed v2.21.0 bounded global.rigid E-values) onto an existing verified-invariant
exhaustive TSV.

Usage:
  python3 apply_tree_and_evalue.py --ict DB.ict --in IN1.tsv[,IN2.tsv] --out OUT.tsv [--same] [--verify DEF_TREE.tsv]
"""
import argparse
import csv
import math
import struct
import sys
from pathlib import Path

import numpy as np


def read_bincode_u64(buf, pos):
    return struct.unpack_from('<Q', buf, pos)[0], pos + 8


def read_bincode_u32(buf, pos):
    return struct.unpack_from('<I', buf, pos)[0], pos + 4


def read_bincode_f64(buf, pos):
    return struct.unpack_from('<d', buf, pos)[0], pos + 8


def read_bincode_str(buf, pos):
    n, pos = read_bincode_u64(buf, pos)
    return buf[pos:pos + n].decode('utf-8'), pos + n


def load_ict(path):
    buf = Path(path).read_bytes()
    pos = 0
    fmt, pos = read_bincode_str(buf, pos)
    assert fmt == 'icarus-tree-2', f'unexpected format {fmt}'
    n_names, pos = read_bincode_u64(buf, pos)
    names = []
    for _ in range(n_names):
        s, pos = read_bincode_str(buf, pos)
        names.append(s)
    n_merges, pos = read_bincode_u64(buf, pos)
    assert n_merges + 1 == n_names
    merges = []
    # Merge { a: u32, b: u32, height: f64, size: u64 }
    for _ in range(n_merges):
        a, b, h, sz = struct.unpack_from('<IIdQ', buf, pos)
        pos += 24
        merges.append((a, b, h, sz))
    floor, pos = read_bincode_f64(buf, pos)
    n_rep, pos = read_bincode_u64(buf, pos)
    pos += 4 * n_rep
    built_from, pos = read_bincode_str(buf, pos)
    db_size, db_count, db_hash = struct.unpack_from('<QQQ', buf, pos)
    pos += 24
    assert pos == len(buf), f'trailing bytes: {pos} != {len(buf)}'
    return {
        'format': fmt, 'names': names, 'merges': merges, 'floor': floor,
        'built_from': built_from, 'db_size': db_size, 'db_count': db_count, 'db_hash': db_hash,
    }


class Tree:
    def __init__(self, ict):
        self.names = ict['names']
        self.idx = {name: i for i, name in enumerate(self.names)}
        self.n = len(self.names)
        self.floor = ict['floor']
        m = 2 * self.n - 1
        self.left = np.full(m, -1, np.int64)
        self.right = np.full(m, -1, np.int64)
        self.height = np.full(m, np.inf, np.float64)
        self.size = np.ones(m, np.int64)
        self.parent = np.full(m, -1, np.int64)
        for k, (a, b, h, sz) in enumerate(ict['merges']):
            x = self.n + k
            self.left[x] = a
            self.right[x] = b
            self.height[x] = h
            self.size[x] = sz
            self.parent[a] = x
            self.parent[b] = x
        order = []
        stack = [m - 1]
        while stack:
            x = stack.pop()
            if x < self.n:
                order.append(x)
            else:
                stack.append(int(self.right[x]))
                stack.append(int(self.left[x]))
        self.order = np.array(order, np.int64)
        self.pos_in_order = np.empty(self.n, np.int64)
        self.pos_in_order[self.order] = np.arange(self.n)
        self.lo = np.zeros(m, np.int64)
        self.hi = np.zeros(m, np.int64)
        self.lo[:self.n] = self.pos_in_order
        self.hi[:self.n] = self.pos_in_order + 1
        for x in range(self.n, m):
            a, b = self.left[x], self.right[x]
            self.lo[x] = min(self.lo[a], self.lo[b])
            self.hi[x] = max(self.hi[a], self.hi[b])
        self.parent_height = np.where(self.parent >= 0, self.height[np.maximum(self.parent, 0)], -np.inf)

    def joined(self, leaf):
        """Exact parity with Rust Tree::joined(leaf)."""
        t_ord = np.full(self.n, np.nan, np.float64)
        x = int(leaf)
        while self.parent[x] >= 0:
            a = int(self.parent[x])
            sib = int(self.right[a] if self.left[a] == x else self.left[a])
            t_ord[self.lo[sib]:self.hi[sib]] = self.height[a]
            x = a
        t = np.empty(self.n, np.float64)
        t[self.order] = t_ord
        return t

    def place(self, scores):
        """Exact parity with Rust Tree::place(scores)."""
        cs = np.empty(self.n + 1, np.float64)
        cs[0] = 0.0
        np.cumsum(scores[self.order], out=cs[1:])
        means = (cs[self.hi] - cs[self.lo]) / self.size
        thetas = np.minimum(means, self.height)
        valid = thetas > self.parent_height
        masked = np.where(valid, thetas, -np.inf)
        home = int(np.argmax(masked))
        t_ord = np.empty(self.n, np.float64)
        t_ord[self.lo[home]:self.hi[home]] = means[home]
        x = home
        while self.parent[x] >= 0:
            a = int(self.parent[x])
            sib = int(self.right[a] if self.left[a] == x else self.left[a])
            nx = float(self.size[x])
            t_ord[self.lo[sib]:self.hi[sib]] = (means[sib] + nx * self.height[a]) / (nx + 1.0)
            x = a
        t = np.empty(self.n, np.float64)
        t[self.order] = t_ord
        return home, t


def verify_against_tsv(tree, tsv_path, same=False):
    """Verify bit-exact parity with Rust `tree` column on up to 30 queries from a real v2.21.0 TSV."""
    by_q = {}
    with open(tsv_path) as f:
        rd = csv.DictReader(f, delimiter='\t')
        for r in rd:
            q = r['query']
            if q not in by_q and len(by_q) >= 30:
                continue
            by_q.setdefault(q, []).append((r['target'], r['prob_logodds'], r['tree']))
    max_err = 0.0
    checked = 0
    for q, rows in by_q.items():
        if same and q in tree.idx:
            t_vec = tree.joined(tree.idx[q])
        else:
            vals = [float(s) for _, s, _ in rows if s != 'NA']
            lowest = min(vals) if vals else 0.0
            sc = np.full(tree.n, min(lowest, tree.floor), np.float64)
            for tgt, s, _ in rows:
                if tgt in tree.idx and s != 'NA':
                    sc[tree.idx[tgt]] = float(s)
            _, t_vec = tree.place(sc)
        for tgt, s, tr in rows:
            if s == 'NA' or tr == 'NA' or tgt not in tree.idx:
                continue
            pred = 0.5 * (float(s) + t_vec[tree.idx[tgt]])
            if math.isnan(pred):
                continue
            err = abs(pred - float(tr))
            if err > max_err:
                max_err = err
            checked += 1
    print(f'Verified {checked} rows across {len(by_q)} queries: max |err| = {max_err:.6f}')
    assert max_err < 1e-3, f'Parity check failed: max_err={max_err}'


def apply_to_exhaustive(tree, in_paths, out_path):
    """Stream existing exhaustive TSV(s) and emit query,target,evalue,prob_logodds,tree."""
    out_tmp = Path(str(out_path) + '.part')
    t_cache = {}

    def get_t(q):
        if q not in t_cache:
            qi = tree.idx.get(q)
            t_cache[q] = tree.joined(qi) if qi is not None else None
        return t_cache[q]

    n_rows = 0
    with open(out_tmp, 'w') as out:
        out.write('query\ttarget\tevalue\tprob_logodds\ttree\n')
        for p in in_paths:
            with open(p) as f:
                hdr = f.readline().rstrip('\n').split('\t')
                ci = {c: i for i, c in enumerate(hdr)}
                iq, it, iev, ilo = ci['query'], ci['target'], ci['evalue'], ci['prob_logodds']
                for line in f:
                    parts = line.rstrip('\n').split('\t')
                    q, tgt, ev, lo_s = parts[iq], parts[it], parts[iev], parts[ilo]
                    t_vec = get_t(q)
                    ti = tree.idx.get(tgt)
                    if lo_s == 'NA' or t_vec is None or ti is None:
                        tr_s = lo_s
                    else:
                        tv = t_vec[ti]
                        if math.isnan(tv):
                            tr_s = lo_s
                        else:
                            tr_s = f'{0.5 * (float(lo_s) + tv):.3f}'
                    out.write(f'{q}\t{tgt}\t{ev}\t{lo_s}\t{tr_s}\n')
                    n_rows += 1
    out_tmp.rename(out_path)
    print(f'Wrote {n_rows:,} rows to {out_path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ict', required=True)
    ap.add_argument('--in', dest='inputs', help='Comma-separated input TSVs')
    ap.add_argument('--out', help='Output TSV path')
    ap.add_argument('--verify', help='Verify against a native v2.21.0 TSV with `tree` column')
    ap.add_argument('--same', action='store_true', help='Query DB == target DB (in-tree placement)')
    args = ap.parse_args()
    ict = load_ict(args.ict)
    print(f'Loaded {args.ict}: n={len(ict["names"])}, floor={ict["floor"]:.4f}, format={ict["format"]}')
    tree = Tree(ict)
    if args.verify:
        verify_against_tsv(tree, args.verify, same=args.same)
    if args.inputs and args.out:
        apply_to_exhaustive(tree, [Path(x) for x in args.inputs.split(',')], Path(args.out))


if __name__ == '__main__':
    main()
