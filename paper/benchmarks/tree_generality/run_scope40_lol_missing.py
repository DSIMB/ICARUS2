#!/usr/bin/env python3
"""Generate the missing LoL-align pairs among the 7,645 non-query SCOPe40 domains
(top-120 Foldseek prefilter neighbors + 3,000 SplitMix64 random pairs for both
full 11,211 and canonical leave-out 10,499) so an authentic 11,211-node LoL-align
SCOPe40 tree (and 10,499-node leave-out tree) can be built when combined with the
existing 3,566 x 11,211 exhaustive data/lolalign/scope40/lolalign.tsv.gz.
"""
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ICARUS_BENCHMARK_ROOT", HERE.parents[2]))
OUT = Path(os.environ.get("ICARUS_TREE_OUT", ROOT / "research" / "tree_generality")) / "scope40_all11k"
FS = Path(
    os.environ.get(
        "FOLDSEEK_BIN",
        shutil.which("foldseek") or str(ROOT / "data" / "tools" / "foldseek-cpu-463739e" / "foldseek" / "bin" / "foldseek"),
    )
)
DB = ROOT / "data" / "lolalign" / "work" / "fsdb" / "scop40"
LOOKUP = ROOT / "data" / "lolalign" / "work" / "fsdb" / "scop40.lookup"
QUERIES = ROOT / "data" / "lolalign" / "scope40" / "queries.txt"
HELDOUT = ROOT / "data" / "v221_bench" / "leaveout_tree" / "scope40" / "heldout.names"
PREF = OUT / "pref120_all11k.tsv"
OUT_TSV = OUT / "lolalign_missing_7k.tsv"


def splitmix64_pairs(n, count, seed=20261112):
    """Exact port of random_pairs in src/tree.rs."""
    mask = (1 << 64) - 1
    s = seed & mask

    def nxt():
        nonlocal s
        s = (s + 0x9e3779b97f4a7c15) & mask
        z = s
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & mask
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & mask
        return z ^ (z >> 31)

    out = []
    if n < 2:
        return out
    seen = set()
    while len(out) < count:
        a = nxt() % n
        b = nxt() % n
        if a == b:
            continue
        if a > b:
            a, b = b, a
        k = (a, b)
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def strip_pdb(s):
    s = s.strip()
    return s[:-4] if s.endswith(".pdb") else s


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    name_to_key = {}
    names_ordered = []
    with open(LOOKUP) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            k = int(p[0])
            nm = strip_pdb(p[1])
            name_to_key[nm] = k
            names_ordered.append(nm)
    print(f"Loaded {len(name_to_key)} keys from scop40.lookup", flush=True)

    scop_lookup = ROOT / "data" / "lolalign" / "analysis_repo" / "scop_lookup.fix.tsv"
    canon_names = [l.split()[0] for l in open(scop_lookup) if l.strip()]
    assert len(canon_names) == 11211

    q3566 = {l.strip() for l in open(QUERIES) if l.strip()}
    held = {l.strip() for l in open(HELDOUT) if l.strip()}
    red_names = [nm for nm in canon_names if nm not in held]
    assert len(red_names) == 10499

    if not PREF.exists():
        print(f"Generating top-120 Foldseek prefilter neighbors -> {PREF}...", flush=True)
        with tempfile.TemporaryDirectory(prefix="pref120_") as td_p:
            td_p = Path(td_p)
            subprocess.run(
                [str(FS), "search", str(DB), str(DB), str(td_p / "aln"), str(td_p / "tmp"),
                 "-s", "9.5", "-e", "inf", "--max-seqs", "120", "--threads", os.environ.get("THREADS", "16"), "-v", "1"],
                check=True,
            )
            subprocess.run(
                [str(FS), "convertalis", str(DB), str(DB), str(td_p / "aln"), str(PREF),
                 "--format-output", "query,target,evalue,bits", "--threads", os.environ.get("THREADS", "16"), "-v", "1"],
                check=True,
            )

    need = set()
    n_pref_rows = 0
    with open(PREF) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 2:
                continue
            n_pref_rows += 1
            a = strip_pdb(p[0])
            b = strip_pdb(p[1])
            if a == b or a in q3566 or b in q3566:
                continue
            ka, kb = name_to_key[a], name_to_key[b]
            if ka > kb:
                ka, kb = kb, ka
            need.add((ka, kb))

    for arr in (canon_names, names_ordered, red_names):
        for i, j in splitmix64_pairs(len(arr), 3000):
            a, b = arr[i], arr[j]
            if a in q3566 or b in q3566:
                continue
            ka, kb = name_to_key[a], name_to_key[b]
            if ka > kb:
                ka, kb = kb, ka
            need.add((ka, kb))

    print(f"Prefilter rows={n_pref_rows:,}; unique missing non-q3566 pairs to align with LoL-align: {len(need):,}", flush=True)

    pairs_sorted = sorted(need)
    threads = os.environ.get("THREADS", "16")
    with tempfile.TemporaryDirectory(prefix="lol_s40_") as td:
        td = Path(td)
        tsv_in = td / "pairs.keys.tsv"
        with open(tsv_in, "w") as out:
            for ka, kb in pairs_sorted:
                out.write(f"{ka}\t{kb}\n")

        pref_db = td / "pref"
        aln_db = td / "aln"
        out_m8 = td / "aln.m8"

        subprocess.run([str(FS), "tsv2db", str(tsv_in), str(pref_db), "--output-dbtype", "7", "-v", "1"], check=True)
        t1 = time.time()
        print(f"Running foldseek lolalign on {len(pairs_sorted):,} pairs ({threads} threads)...", flush=True)
        subprocess.run([
            str(FS), "lolalign", str(DB), str(DB), str(pref_db), str(aln_db),
            "--lolalign-multidomain", "0", "-a", "1", "--threads", threads, "-v", "1",
        ], check=True)
        t2 = time.time()
        print(f"lolalign finished in {t2 - t1:.1f}s; running convertalis...", flush=True)
        subprocess.run([
            str(FS), "convertalis", str(DB), str(DB), str(aln_db), str(out_m8),
            "--format-output", "query,target,evalue,prob,qtmscore,ttmscore",
            "--threads", threads, "-v", "1",
        ], check=True)

        n_rows = 0
        with open(out_m8) as fin, open(OUT_TSV, "w") as fout:
            fout.write("query\ttarget\tlolscore\tprob\tqtmscore\tttmscore\n")
            for line in fin:
                p = line.rstrip("\n").split("\t")
                if len(p) < 6:
                    continue
                fout.write(f"{strip_pdb(p[0])}\t{strip_pdb(p[1])}\t{p[2]}\t{p[3]}\t{p[4]}\t{p[5]}\n")
                n_rows += 1
        print(f"Wrote {n_rows:,} rows -> {OUT_TSV} (total {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
