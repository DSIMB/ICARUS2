#!/usr/bin/env python3
"""Values of the two examples of Figure 5 (panels f, g), read from the alignments of the benchmark runs.

f  Protein kinases (HOMSTRAD family `kinase`, 15 structures, test half; default method of `icarus msa`).
   Reference: HOMSTRAD alignment. For every reference column, the reference residue pairs each program
   puts in one column (scorer: research/msta/final_score.py, the scorer of Fig. 5a). Per residue of
   cAMP-dependent protein kinase (1cdk chain A): the reference pairs of that residue with the residues of the
   other structures (one per structure in its reference column, 14 at most) and how many the program recovers;
   residue numbers are those of the PDB entry (file residue i is PDB residue i + 7).
g  Glutathione synthetases (BAliBASE reference 8 family `gsh`, 18 AlphaFold DB v6 models; `--method star`).
   Reference: BAliBASE core blocks between proteins whose two segments are in the other order
   (scorer: benchmark/msa/score.py as used by research/msta/score_ref.py, the scorer of Fig. 5c).

Alignments: ICARUS 2.21.0 from data/v221_rerun/msa (the runs behind Fig. 5a,c); the other programs from
data/msta/final/test/moved/homstrad/kinase, data/capabilities/balibase8/runs/sets/gsh and
data/lolalign/pairwise/msa/balibase8/gsh (FoldMason refined). Nothing is run here.

Writes fig5_build/kinase_columns.tsv, kinase_sp.tsv, kinase_pka_residue.tsv, gsh_segments.tsv, gsh_sp.tsv,
gsh_pairs.tsv, gsh_colour.tsv and asserts that every total equals the benchmark's score files.
"""
import collections
import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = Path(os.environ.get("ICARUS_BENCHMARK_ROOT", HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "benchmarks" / "helpers"))
sys.path.insert(0, str(R / "research" / "msta"))
sys.path.insert(0, str(R / "benchmark" / "msa"))
import final_score as F  # noqa: E402
from score import fasta_columns, icarus_columns, read_fasta, read_pdb  # noqa: E402

B = Path(os.environ.get("ICARUS_FIG_OUT", HERE / "out")) / "fig5_build"
os.makedirs(B, exist_ok=True)


def write(name, header, rows):
    with open(B / name, "w") as f:
        f.write("\t".join(header) + "\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")


# ------------------------------------------------------------------ f: protein kinases
KIN_IN = R / "data/msta/final/inputs/moved/homstrad/kinase"
KIN_OT = R / "data/msta/final/test/moved/homstrad/kinase"
KIN_IC = R / "data/v221_rerun/msa/test/homstrad/kinase"
KTOOLS = [("ICARUS", "v221"), ("FoldMason refined", "foldmason_refine"), ("FoldMason", "foldmason"),
          ("US-align -mm 4", "usalign"), ("mTM-align", "mtmalign")]
PKA, PKA_OFFSET = "1cdka", 7

pdbs = sorted((KIN_IN / "pdbs").glob("*.pdb"))
names = [p.stem for p in pdbs]
data = [F.read_ca(p) for p in pdbs]
seqs = [d[0] for d in data]
refcols, _ = F.fasta_columns(read_fasta(KIN_IN / "kinase_msa.fasta"), names, seqs)
refcols = [c for c in refcols if len(c) >= 2]
pka = names.index(PKA)
assert data[pka][2][0][2] == "1" and seqs[pka][42:48] == "GTGSFG" and seqs[pka][176:179] == "DFG"

kin_cols = {}
for lab, tag in KTOOLS:
    if tag == "v221":
        doc = json.load(open(KIN_IC / "v221" / "msa.json"))
        assert doc["icarus_version"] == "2.21.0"
        kin_cols[lab], _ = F.json_columns(doc, names, seqs)
    else:
        kin_cols[lab], _ = F.fasta_columns(read_fasta(KIN_OT / f"{tag}.fasta"), names, seqs)

rows_col, rows_sp = [], []
per_res = collections.defaultdict(dict)
for lab, tag in KTOOLS:
    col_of = {c: k for k, col in enumerate(kin_cols[lab]) for c in col}
    tot = hit = 0
    for ci, col in enumerate(refcols):
        n = h = 0
        r = [c for c in col if c[0] == pka]
        if r:                              # pairs of the cAMP-dependent protein kinase residue with the other structures
            own = [c in col_of and r[0] in col_of and col_of[c] == col_of[r[0]] for c in col if c[0] != pka]
            per_res[r[0][1] + 1 + PKA_OFFSET][lab] = (sum(own), len(own))
        for i in range(len(col)):
            for j in range(i + 1, len(col)):
                n += 1
                h += col[i] in col_of and col_of[col[i]] == col_of.get(col[j], -1)
        tot += n
        hit += h
        res = r[0][1] + 1 + PKA_OFFSET if r else ""
        rows_col.append((lab, ci, res, h, n))
    sp = 100.0 * hit / tot
    src = (KIN_IC / "final.v221.tsv") if tag == "v221" else (KIN_OT / f"final.{tag}.tsv")
    cells = open(src).read().strip().split("\n")[-1].split("\t")     # one line, no header: family members tool ...
    assert cells[0] == "kinase" and cells[2] == tag and cells[3] == "ok", cells
    bench = {"sp": cells[5], "user_s": cells[18]}
    assert abs(sp - float(bench["sp"])) < 0.006, (lab, sp, bench["sp"])
    rows_sp.append((lab, "%.2f" % sp, hit, tot, bench["user_s"], src.relative_to(R)))
write("kinase_columns.tsv", ["program", "reference_column", "pka_residue", "pairs_found", "pairs"], rows_col)
write("kinase_sp.tsv", ["program", "sp_pct", "pairs_found", "pairs", "cpu_user_s", "benchmark_file"], rows_sp)
write("kinase_pka_residue.tsv", ["pka_residue"] + [f"{lab}|found" for lab, _ in KTOOLS] + ["pairs"],
      [[r] + [per_res[r][lab][0] for lab, _ in KTOOLS] + [per_res[r][KTOOLS[0][0]][1]] for r in sorted(per_res)])
print("kinase:", " ".join("%s %s" % (r[0], r[1]) for r in rows_sp))

# ------------------------------------------------------------------ g: glutathione synthetases
G_SET = R / "data/capabilities/balibase8/sets/gsh"
G_OT = R / "data/capabilities/balibase8/runs/sets/gsh"
G_IC = R / "data/v221_rerun/msa/cap/balibase8/runs/sets/gsh"
G_FR = R / "data/lolalign/pairwise/msa/balibase8/gsh"
GTOOLS = [("ICARUS (star)", "icarus_star"), ("ICARUS", "icarus"), ("FoldMason refined", "foldmason_refine"),
          ("FoldMason", "foldmason"), ("US-align -mm 4", "usalign"), ("mTM-align", "mtmalign")]

pdbs = sorted((G_SET / "pdbs").glob("*.pdb"))
gnames = [p.stem for p in pdbs]
gdata = [read_pdb(p) for p in pdbs]
gseqs = [x[0] for x in gdata]
ref = json.load(open(G_SET / "gsh_ref.json"))
assert ref["names"] == gnames
gref = [tuple(tuple(c) for c in col) for col in ref["columns"]]
order = {}
for line in csv.DictReader(open(R / "data/capabilities/balibase8/members.tsv"), delimiter="\t"):
    if line["family"] == "gsh":
        order[line["sequence"]] = line["domain_order"]
euk = [i for i, n in enumerate(gnames) if order[n] == "GSH1 > GSH2"]
bac = [i for i, n in enumerate(gnames) if order[n] == "GSH2 > GSH1"]
assert len(euk) == 12 and len(bac) == 5 and len(gnames) == 18

# segment of a reference pair: A = the residues first in the eukaryotic chain and last in the bacterial one
by_pair = collections.defaultdict(list)
for col in gref:
    (a, b) = col if col[0][0] in euk else (col[1], col[0])
    assert a[0] in euk and b[0] in bac, col
    by_pair[(a[0], b[0])].append((a[1], b[1], col))
seg = {}
bounds = {}
for k, lst in by_pair.items():
    lst.sort()
    cut = max(range(1, len(lst)), key=lambda i: lst[i - 1][1] - lst[i][1])   # the largest drop in the bacterial chain
    for i, (ea, ba, col) in enumerate(lst):
        seg[col] = "A" if i < cut else "B"
    assert max(x[1] for x in lst[cut:]) < min(x[1] for x in lst[:cut]), k
    bounds[k] = (lst[0][0], lst[cut - 1][0], lst[cut][0], lst[-1][0],
                 lst[0][1], lst[cut - 1][1], lst[cut][1], lst[-1][1])

gcols = {}
for lab, tag in GTOOLS:
    if tag.startswith("icarus"):
        doc = json.load(open(G_IC / tag / "msa.json"))
        assert doc["icarus_version"] == "2.21.0"
        gcols[lab] = icarus_columns(doc, gnames, gseqs)[0]
    elif tag == "foldmason_refine":
        gcols[lab] = fasta_columns(read_fasta(G_FR / "foldmason_refine.fasta"), gnames, gseqs)[0]
    else:
        gcols[lab] = fasta_columns(read_fasta(G_OT / f"{tag}.fasta"), gnames, gseqs)[0]


def bench_gsh(tag):
    f = {"icarus_star": G_IC.parent / "scores.icarus_star.tsv", "icarus": G_IC.parent / "scores.icarus.tsv",
         "foldmason_refine": G_FR.parent / "scores.foldmason_refine.tsv"}.get(tag, G_OT.parent / "scores.others.tsv")
    for r in csv.DictReader(open(f), delimiter="\t"):
        if r["family"] == "gsh" and r["tool"] == tag:
            return float(r["sp_fwd"]), r["seconds"], f
    raise KeyError(tag)


rows_seg, rows_gsp, rows_pair = [], [], []
for lab, tag in GTOOLS:
    col_of = {c: k for k, col in enumerate(gcols[lab]) for c in col}
    hit, tot = collections.Counter(), collections.Counter()
    ph, pt = collections.Counter(), collections.Counter()
    for col in gref:
        a, b = col
        ok = a in col_of and col_of[a] == col_of.get(b, -1)
        s = seg[col]
        tot[s] += 1
        hit[s] += ok
        k = (a[0], b[0]) if a[0] in euk else (b[0], a[0])
        pt[k + (s,)] += 1
        ph[k + (s,)] += ok
    sp = 100.0 * sum(hit.values()) / sum(tot.values())
    bsp, secs, src = bench_gsh(tag)
    assert abs(sp - bsp) < 0.006, (lab, sp, bsp)
    for s in "AB":
        rows_seg.append((lab, s, "%.2f" % (100.0 * hit[s] / tot[s]), hit[s], tot[s]))
    rows_gsp.append((lab, "%.2f" % sp, sum(hit.values()), sum(tot.values()), secs, src.relative_to(R)))
    one = 0
    for (e, b) in sorted(by_pair):
        fa = 100.0 * ph[(e, b, "A")] / pt[(e, b, "A")]
        fb = 100.0 * ph[(e, b, "B")] / pt[(e, b, "B")]
        one += min(fa, fb) < 10.0
        rows_pair.append((lab, gnames[e], gnames[b], "%.1f" % fa, "%.1f" % fb))
    print("gsh %-18s SP %.2f  A %.1f  B %.1f  pairs with one segment under 10 %%: %d of %d" % (
        lab, sp, 100.0 * hit["A"] / tot["A"], 100.0 * hit["B"] / tot["B"], one, len(by_pair)))
write("gsh_segments.tsv", ["program", "segment", "pct", "pairs_found", "pairs"], rows_seg)
write("gsh_sp.tsv", ["program", "sp_pct", "pairs_found", "pairs", "seconds", "benchmark_file"], rows_gsp)
write("gsh_pairs.tsv", ["program", "eukaryotic", "bacterial", "segment_A_pct", "segment_B_pct"], rows_pair)

# colours of the renders and of the diagram: human and E. coli enzymes, segment by the reference blocks
h, e = gnames.index("GSHB_HUMAN"), gnames.index("GSHB_ECOLI")
ea0, ea1, eb0, eb1, ba0, ba1, bb0, bb1 = bounds[(h, e)]


def resid(path):
    out = []
    for line in open(path):
        if line.startswith("ATOM") and line[12:16] == " CA ":
            out.append(int(line[22:26]))
    return out


rh, re_ = resid(G_SET / "pdbs" / "GSHB_HUMAN.pdb"), resid(G_SET / "pdbs" / "GSHB_ECOLI.pdb")
write("gsh_colour.tsv",
      ["protein", "residues_in_model", "first_resid", "last_resid", "segment", "ref_first_resid", "ref_last_resid"],
      [("GSHB_HUMAN", len(rh), rh[0], rh[-1], "A", rh[ea0], rh[ea1]),
       ("GSHB_HUMAN", len(rh), rh[0], rh[-1], "B", rh[eb0], rh[eb1]),
       ("GSHB_ECOLI", len(re_), re_[0], re_[-1], "A", re_[ba0], re_[ba1]),
       ("GSHB_ECOLI", len(re_), re_[0], re_[-1], "B", re_[bb0], re_[bb1])])
print(open(B / "gsh_colour.tsv").read())
