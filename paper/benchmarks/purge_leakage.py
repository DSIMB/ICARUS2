#!/usr/bin/env python3
"""Blameless Sequence + 3D Structural Anti-Leakage Check & Purge for H2, H1-domains, H1-chains.

Checks every structure in H2 (5,544 PDB domains), H1-domains (8,000 AF domains), and
H1-chains (2,000 AF chains) against ALL training and tuning pools:
  - TRAIN_MODEL:
      * D1 + D3 (E-value null training pool, data/evalue/structures.jsonl)
      * fold_prob 19,574 clean-pool domains (homology_coef.rs & homology_seq_coef.rs)
  - TRAIN_TUNING (union with TRAIN_MODEL = TRAIN_ALL):
      * SCOPe40 (11,211 domains, data/scop40/pdb/)
      * fast_expansion (hubdev_q2055 + controls dom_Q/dom_T/hub_Q/hub_T)
      * precluster/step8 (dev_q_names + dev_db_names)
      * independent/A (1,877 PDB-new domains) and independent/B (200 queries)

Checks performed for every test structure:
  1. Exact ID / UniProt accession / PDB-4-char+chain match
  2. MMseqs2 high-sensitivity sequence search (-s 7.5, pident >= 0.30 or E <= 1e-3)
  3. Foldseek 3D structural search (-s 9.5 --alignment-type 1, TM-align scores qtmscore/ttmscore)
     using native --mask-bfactor-threshold 70 for AlphaFold models
  4. CATH/SCOP/ECOD fold-key overlap against TRAIN_MODEL

Outputs:
  data/v221_bench/purge/<set>_audit.tsv    (per-structure leakage metrics & tier flags)
  data/v221_bench/purge/summary.json       (exact counts and tier masks)
"""
import argparse
import csv
import gzip
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('ICARUS_BENCHMARK_ROOT', Path(__file__).resolve().parents[2]))
DATA = ROOT / 'data'
PROBTEST = DATA / 'evalue' / 'probtest'
OUT = DATA / 'v221_bench' / 'purge'
FS = Path(os.environ.get('FOLDSEEK_BIN', shutil.which('foldseek') or str(DATA / 'tools' / 'foldseek')))
MMSEQS = Path(os.environ.get('MMSEQS_BIN', shutil.which('mmseqs') or 'mmseqs'))

AA3 = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
    'MSE': 'M', 'SEC': 'C', 'PYL': 'K', 'ASX': 'B', 'GLX': 'Z',
}


def pdb_seq(path: Path) -> str:
    seq = []
    seen = set()
    opener = gzip.open if str(path).endswith('.gz') else open
    try:
        with opener(path, 'rt', errors='replace') as fh:
            for line in fh:
                if line.startswith('ENDMDL'):
                    break
                if line.startswith('ATOM  ') and line[12:16].strip() == 'CA':
                    alt = line[16]
                    if alt not in (' ', 'A', '1'):
                        continue
                    key = (line[21], line[22:27])
                    if key in seen:
                        continue
                    seen.add(key)
                    seq.append(AA3.get(line[17:20].strip().upper(), 'X'))
    except Exception:
        return ''
    return ''.join(seq)


def extract_uniprot(name: str):
    m = re.match(r'^AF-([A-Z0-9]+)-F\d+', name)
    if m:
        return m.group(1)
    # H1 domain / chain style: e.g. A0A024RBG1_d1 or P12345_g1 or A0A024RBG1
    m = re.match(r'^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:[_.-]|$)', name)
    if m:
        return m.group(1)
    return None


def extract_pdb_chain(name: str):
    # SCOP style d1abc_a or d1abca_
    m = re.match(r'^d([0-9][a-z0-9]{3})([a-z0-9_])', name.lower())
    if m:
        return f'{m.group(1)}_{m.group(2)}'
    # CATH style 1abcA00 or 1abc_A
    m = re.match(r'^([0-9][a-z0-9]{3})_?([a-z0-9])', name.lower())
    if m:
        return f'{m.group(1)}_{m.group(2)}'
    return None


def read_npz_names(npz_path: Path):
    """Read ONLY names.npy from a large .npz without loading multi-GB X.npy."""
    with zipfile.ZipFile(npz_path) as zf:
        with zf.open('names.npy') as fh:
            arr = np.load(fh, allow_pickle=True)
            return [str(x) for x in arr]


def strip_ext(name: str) -> str:
    for ext in ('.pdb.gz', '.cif.gz', '.pdb', '.cif', '.ent'):
        if name.endswith(ext):
            return name[:-len(ext)]
    return name


def collect_pools():
    """Collect (id -> Path) for TRAIN_MODEL and TRAIN_TUNING, plus TRAIN_MODEL fold keys."""
    model_files = {}   # id -> (path, is_af)
    tuning_files = {}  # id -> (path, is_af)
    tuning_ids_only = set()
    model_fold_keys = set()

    # 1. D1 + D3 from data/evalue/structures.jsonl
    with open(DATA / 'evalue' / 'structures.jsonl') as fh:
        for line in fh:
            r = json.loads(line)
            if r.get('part') in ('D1', 'D3'):
                sid = r['id']
                p = Path(r['file'])
                is_af = (r.get('arm') == 'af')
                if p.exists():
                    model_files[sid] = (p, is_af)
                for k in r.get('keys', ()):
                    model_fold_keys.add(k)
                for ns, vals in r.get('fold', {}).items():
                    for v in vals:
                        model_fold_keys.add(f'{ns}:{v}')

    # 2. fold_prob 19,574 clean-pool domains
    fp_names = read_npz_names(DATA / 'fold_prob' / 'step3' / 'rows.npz')
    dom_dir = DATA / 'evalue' / 'pdb' / 'domains'
    fp_set = {strip_ext(n) for n in fp_names}
    for n in fp_set:
        p = dom_dir / f'{n}.pdb'
        if p.exists() and n not in model_files:
            model_files[n] = (p, False)
    # Also gather fold keys of fold_prob domains from structures.jsonl (any part)
    with open(DATA / 'evalue' / 'structures.jsonl') as fh:
        for line in fh:
            r = json.loads(line)
            if r['id'] in fp_set:
                for k in r.get('keys', ()):
                    model_fold_keys.add(k)
                for ns, vals in r.get('fold', {}).items():
                    for v in vals:
                        model_fold_keys.add(f'{ns}:{v}')

    # 3. SCOPe40 (11,211 domains)
    scop_dir = DATA / 'scop40' / 'pdb'
    for p in scop_dir.iterdir():
        if p.is_file():
            sid = strip_ext(p.name)
            if sid not in model_files:
                tuning_files[sid] = (p, False)

    # 4. fast_expansion dev domains / chains
    for txt in [
        DATA / 'fast_expansion' / 'runs' / 'hubdev_q2055_names.txt',
        DATA / 'fast_expansion' / 'controls' / 'inputs' / 'dom_Q.txt',
        DATA / 'fast_expansion' / 'controls' / 'inputs' / 'dom_T.txt',
        DATA / 'fast_expansion' / 'controls' / 'inputs' / 'hub_Q.txt',
        DATA / 'fast_expansion' / 'controls' / 'inputs' / 'hub_T.txt',
    ]:
        if txt.exists():
            for line in open(txt):
                sid = strip_ext(line.strip())
                if not sid:
                    continue
                tuning_ids_only.add(sid)
                if sid not in model_files and sid not in tuning_files:
                    p = dom_dir / f'{sid}.pdb'
                    if p.exists():
                        tuning_files[sid] = (p, False)

    # 5. independent/A (1,877 PDB-new domains)
    ind_a = DATA / 'evalue' / 'independent' / 'A' / 'structs'
    if ind_a.exists():
        for p in ind_a.iterdir():
            if p.is_file():
                sid = strip_ext(p.name)
                if sid not in model_files and sid not in tuning_files:
                    tuning_files[sid] = (p, False)

    # 6. independent/B queries & precluster/step8 dev queries + 100k AF dev DB (IDs + sequences)
    ind_b_q = DATA / 'evalue' / 'independent' / 'B' / 'queries_full'
    if ind_b_q.exists():
        for p in ind_b_q.iterdir():
            if p.is_file():
                sid = strip_ext(p.name)
                if sid not in model_files and sid not in tuning_files:
                    tuning_files[sid] = (p, True)
    for txt in [
        DATA / 'precluster' / 'step8' / 'runs' / 'dev_q_names.txt',
        DATA / 'precluster' / 'step8' / 'runs' / 'dev_db_names.txt',
    ]:
        if txt.exists():
            for line in open(txt):
                sid = strip_ext(line.strip())
                if sid:
                    tuning_ids_only.add(sid)

    return model_files, tuning_files, tuning_ids_only, model_fold_keys


def write_fasta_from_files(file_map, out_fa: Path):
    n = 0
    with open(out_fa, 'w') as fh:
        for sid, (p, _) in file_map.items():
            seq = pdb_seq(p)
            if seq:
                fh.write(f'>{sid}\n{seq}\n')
                n += 1
    return n


def build_foldseek_db(file_map, db_path: Path, tmp_dir: Path, threads: int):
    """Build one Foldseek DB handling PDB (no bfactor mask) and AF (native --mask-bfactor-threshold 70)."""
    pdb_dir = tmp_dir / f'{db_path.name}_pdb'
    af_dir = tmp_dir / f'{db_path.name}_af'
    pdb_dir.mkdir(parents=True, exist_ok=True)
    af_dir.mkdir(parents=True, exist_ok=True)
    n_pdb = n_af = 0
    for sid, (p, is_af) in file_map.items():
        ext = '.pdb.gz' if str(p).endswith('.gz') else '.pdb'
        dst = (af_dir if is_af else pdb_dir) / f'{sid}{ext}'
        if not dst.exists():
            os.symlink(p.resolve(), dst)
        if is_af:
            n_af += 1
        else:
            n_pdb += 1
    if n_pdb > 0 and n_af == 0:
        subprocess.run([str(FS), 'createdb', str(pdb_dir), str(db_path), '--threads', str(threads), '-v', '1'], check=True)
    elif n_af > 0 and n_pdb == 0:
        subprocess.run([str(FS), 'createdb', str(af_dir), str(db_path), '--mask-bfactor-threshold', '70',
                        '--threads', str(threads), '-v', '1'], check=True)
    else:
        db_p = tmp_dir / f'{db_path.name}_part_pdb'
        db_a = tmp_dir / f'{db_path.name}_part_af'
        subprocess.run([str(FS), 'createdb', str(pdb_dir), str(db_p), '--threads', str(threads), '-v', '1'], check=True)
        subprocess.run([str(FS), 'createdb', str(af_dir), str(db_a), '--mask-bfactor-threshold', '70',
                        '--threads', str(threads), '-v', '1'], check=True)
        # Concatenate main, _ss, _ca, _h
        for suf in ('', '_ss', '_ca', '_h'):
            subprocess.run([str(FS), 'concatdbs', f'{db_p}{suf}', f'{db_a}{suf}', f'{db_path}{suf}',
                            '--threads', str(threads), '-v', '1'], check=True)
        # Merge lookup files (re-indexing second DB keys)
        n1 = sum(1 for _ in open(f'{db_p}.lookup'))
        with open(f'{db_path}.lookup', 'w') as out_l:
            for line in open(f'{db_p}.lookup'):
                out_l.write(line)
            for line in open(f'{db_a}.lookup'):
                parts = line.rstrip('\n').split('\t')
                parts[0] = str(int(parts[0]) + n1)
                out_l.write('\t'.join(parts) + '\n')


def run_mmseqs_hits(q_fa: Path, t_fa: Path, tmp_dir: Path, threads: int):
    """Run MMseqs2 -s 7.5 and return {q: (max_pident, min_evalue, best_target)}."""
    out_m8 = tmp_dir / f'mm_{q_fa.stem}_vs_{t_fa.stem}.m8'
    sub_tmp = tmp_dir / f'mmtmp_{q_fa.stem}_{t_fa.stem}'
    sub_tmp.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        str(MMSEQS), 'easy-search', str(q_fa), str(t_fa), str(out_m8), str(sub_tmp),
        '-s', '7.5', '-e', '0.01', '--max-seqs', '1000',
        '--format-output', 'query,target,fident,evalue,qcov,tcov',
        '--threads', str(threads), '-v', '1',
    ], check=True)
    hits = {}
    with open(out_m8) as fh:
        for line in fh:
            q, t, fid, ev, qcov, tcov = line.rstrip('\n').split('\t')
            fid, ev = float(fid), float(ev)
            cur = hits.get(q)
            if cur is None:
                hits[q] = [fid, ev, t]
            else:
                if fid > cur[0]:
                    cur[0] = fid
                if ev < cur[1]:
                    cur[1] = ev
                    cur[2] = t
    shutil.rmtree(sub_tmp, ignore_errors=True)
    return hits


def run_foldseek_tm(q_db: Path, t_db: Path, tmp_dir: Path, threads: int):
    """Run Foldseek -s 9.5 --alignment-type 1 (TM-align) and return {q: (max_tm, best_t)}."""
    aln = tmp_dir / f'fs_{q_db.name}_vs_{t_db.name}_aln'
    m8 = tmp_dir / f'fs_{q_db.name}_vs_{t_db.name}.m8'
    sub_tmp = tmp_dir / f'fstmp_{q_db.name}_{t_db.name}'
    sub_tmp.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        str(FS), 'search', str(q_db), str(t_db), str(aln), str(sub_tmp),
        '-s', '9.5', '--max-seqs', '1000', '--alignment-type', '1', '-e', '10', '-a',
        '--threads', str(threads), '-v', '1',
    ], check=True)
    subprocess.run([
        str(FS), 'convertalis', str(q_db), str(t_db), str(aln), str(m8),
        '--format-output', 'query,target,qtmscore,ttmscore,alntmscore,evalue',
        '--threads', str(threads), '-v', '1',
    ], check=True)
    hits = {}
    with open(m8) as fh:
        for line in fh:
            q, t, qtm, ttm, atm, ev = line.rstrip('\n').split('\t')
            q = strip_ext(q)
            t = strip_ext(t)
            tm = max(float(qtm), float(ttm))
            cur = hits.get(q)
            if cur is None or tm > cur[0]:
                hits[q] = (tm, t)
    shutil.rmtree(sub_tmp, ignore_errors=True)
    return hits


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('-t', '--threads', type=int, default=16)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    print('Collecting all training and tuning pools...', flush=True)
    model_files, tuning_files, tuning_ids_only, model_fold_keys = collect_pools()
    print(f'TRAIN_MODEL: {len(model_files):,} 3D structures, {len(model_fold_keys):,} fold keys', flush=True)
    print(f'TRAIN_TUNING (extra 3D): {len(tuning_files):,}, extra IDs (incl. step8 100k): {len(tuning_ids_only):,}', flush=True)

    # Exact ID / UniProt / PDB-chain lookup sets
    model_ids = set(model_files)
    model_up = {u for s in model_ids if (u := extract_uniprot(s))}
    model_pdb = {p for s in model_ids if (p := extract_pdb_chain(s))}

    all_ids = model_ids | set(tuning_files) | tuning_ids_only
    all_up = {u for s in all_ids if (u := extract_uniprot(s))}
    all_pdb = {p for s in all_ids if (p := extract_pdb_chain(s))}

    with tempfile.TemporaryDirectory(prefix='icarus_purge_', dir='/tmp') as td:
        tmp = Path(td)
        # Write FASTAs for TRAIN_MODEL and TRAIN_TUNING (3D pools)
        print('Extracting sequences of TRAIN_MODEL and TRAIN_TUNING...', flush=True)
        fa_model = tmp / 'train_model.fa'
        n_m = write_fasta_from_files(model_files, fa_model)
        fa_tune = tmp / 'train_tuning.fa'
        n_t = write_fasta_from_files(tuning_files, fa_tune)
        print(f'Extracted {n_m:,} TRAIN_MODEL seqs and {n_t:,} TRAIN_TUNING seqs', flush=True)

        # Build Foldseek DBs for TRAIN_MODEL and TRAIN_TUNING
        print('Building Foldseek 3D DBs for TRAIN_MODEL and TRAIN_TUNING...', flush=True)
        db_model = tmp / 'db_model'
        db_tune = tmp / 'db_tune'
        build_foldseek_db(model_files, db_model, tmp, args.threads)
        build_foldseek_db(tuning_files, db_tune, tmp, args.threads)

        summary = {
            'train_model_structures': len(model_files),
            'train_model_fold_keys': len(model_fold_keys),
            'train_tuning_3d_structures': len(tuning_files),
            'train_all_ids': len(all_ids),
            'sets': {},
        }

        for set_name, is_af in (('h2', False), ('h1_domains', True), ('h1_chains', True)):
            print(f'\n=== Auditing {set_name} ===', flush=True)
            z = np.load(PROBTEST / f'labels_{set_name}.npz', allow_pickle=True)
            names = [str(x) for x in z['names']]
            keys = json.loads(str(z['keys']))
            struct_dir = PROBTEST / 'structs' / set_name
            q_files = {}
            for s in names:
                p = struct_dir / f'{s}.pdb'
                if not p.exists():
                    p = struct_dir / f'{s}.pdb.gz'
                assert p.exists(), f'Missing structure file for {set_name}/{s}'
                q_files[s] = (p, is_af)

            fa_q = tmp / f'{set_name}.fa'
            write_fasta_from_files(q_files, fa_q)
            db_q = tmp / f'db_{set_name}'
            build_foldseek_db(q_files, db_q, tmp, args.threads)

            print(f'  [{set_name}] MMseqs2 vs TRAIN_MODEL & TRAIN_TUNING...', flush=True)
            seq_m = run_mmseqs_hits(fa_q, fa_model, tmp, args.threads)
            seq_t = run_mmseqs_hits(fa_q, fa_tune, tmp, args.threads)

            print(f'  [{set_name}] Foldseek 3D TM-align vs TRAIN_MODEL & TRAIN_TUNING...', flush=True)
            tm_m = run_foldseek_tm(db_q, db_model, tmp, args.threads)
            tm_t = run_foldseek_tm(db_q, db_tune, tmp, args.threads)

            # Compile per-structure verification table
            rows = []
            counts = {
                'total': len(names),
                'exact_model': 0, 'exact_all': 0,
                'seq30_or_e3_model': 0, 'seq30_or_e3_all': 0,
                'tm65_model': 0, 'tm65_all': 0,
                'tm70_model': 0, 'tm70_all': 0,
                'fold_overlap_model': 0,
                'keep_tier1_seq_clean_model': 0,
                'keep_tier1_seq_clean_all': 0,
                'keep_tier2_blameless_tm65_model': 0,
                'keep_tier2_blameless_tm65_all': 0,
                'keep_tier2_blameless_tm70_all': 0,
                'keep_tier3_unseen_fold_tm50': 0,
            }
            for s, ks in zip(names, keys):
                up = extract_uniprot(s)
                pc = extract_pdb_chain(s)
                ex_m = (s in model_ids) or (up is not None and up in model_up) or (pc is not None and pc in model_pdb)
                ex_a = ex_m or (s in all_ids) or (up is not None and up in all_up) or (pc is not None and pc in all_pdb)

                sm_id, sm_e, sm_t = seq_m.get(s, [0.0, 1e9, '-'])
                st_id, st_e, st_t = seq_t.get(s, [0.0, 1e9, '-'])
                sa_id = max(sm_id, st_id)
                sa_e = min(sm_e, st_e)

                seq_leak_m = ex_m or (sm_id >= 0.30) or (sm_e <= 1e-3)
                seq_leak_a = ex_a or (sa_id >= 0.30) or (sa_e <= 1e-3)

                tm_mv, tm_mt = tm_m.get(s, (0.0, '-'))
                tm_tv, tm_tt = tm_t.get(s, (0.0, '-'))
                tm_av = max(tm_mv, tm_tv)

                fold_ov = any(k in model_fold_keys for k in ks)

                t1_m = not seq_leak_m
                t1_a = not seq_leak_a
                t2_m65 = t1_m and (tm_mv < 0.65)
                t2_a65 = t1_a and (tm_av < 0.65)
                t2_a70 = t1_a and (tm_av < 0.70)
                t3_unseen = t1_a and (not fold_ov) and (tm_mv < 0.50)

                counts['exact_model'] += int(ex_m)
                counts['exact_all'] += int(ex_a)
                counts['seq30_or_e3_model'] += int(seq_leak_m)
                counts['seq30_or_e3_all'] += int(seq_leak_a)
                counts['tm65_model'] += int(tm_mv >= 0.65)
                counts['tm65_all'] += int(tm_av >= 0.65)
                counts['tm70_model'] += int(tm_mv >= 0.70)
                counts['tm70_all'] += int(tm_av >= 0.70)
                counts['fold_overlap_model'] += int(fold_ov)
                counts['keep_tier1_seq_clean_model'] += int(t1_m)
                counts['keep_tier1_seq_clean_all'] += int(t1_a)
                counts['keep_tier2_blameless_tm65_model'] += int(t2_m65)
                counts['keep_tier2_blameless_tm65_all'] += int(t2_a65)
                counts['keep_tier2_blameless_tm70_all'] += int(t2_a70)
                counts['keep_tier3_unseen_fold_tm50'] += int(t3_unseen)

                rows.append([
                    s, int(ex_m), int(ex_a),
                    f'{sm_id:.4f}', f'{sm_e:.3e}', sm_t,
                    f'{sa_id:.4f}', f'{sa_e:.3e}',
                    f'{tm_mv:.4f}', tm_mt, f'{tm_av:.4f}',
                    int(fold_ov), int(t1_m), int(t1_a), int(t2_m65), int(t2_a65), int(t2_a70), int(t3_unseen),
                ])

            audit_path = OUT / f'{set_name}_audit.tsv'
            with open(audit_path, 'w', newline='') as fh:
                w = csv.writer(fh, delimiter='\t')
                w.writerow([
                    'name', 'exact_model', 'exact_all',
                    'seq_id_model', 'seq_e_model', 'seq_hit_model',
                    'seq_id_all', 'seq_e_all',
                    'tm3d_model', 'tm3d_hit_model', 'tm3d_all',
                    'fold_overlap_model',
                    'tier1_seq_clean_model', 'tier1_seq_clean_all',
                    'tier2_tm65_model', 'tier2_tm65_all', 'tier2_tm70_all',
                    'tier3_unseen_tm50',
                ])
                w.writerows(rows)
            summary['sets'][set_name] = counts
            print(f'  [{set_name}] {json.dumps(counts)}', flush=True)

    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'\nWrote {OUT / "summary.json"}', flush=True)


if __name__ == '__main__':
    main()
