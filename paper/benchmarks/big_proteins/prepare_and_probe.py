#!/usr/bin/env python3
"""Download candidate giant cryo-EM/X-ray structures, extract clean single-chain PDBs,
and probe ICARUS2 alignments across ~15 candidate giant protein pairs.
"""
import gzip
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("ICARUS_BENCHMARK_ROOT", Path(__file__).resolve().parents[3]))
BASE = Path(os.environ.get("ICARUS_BIG_PROTEINS_DIR", ROOT / "research" / "big_proteins"))
RAW = BASE / "structures" / "raw"
CLEAN = BASE / "structures" / "probe"
RAW.mkdir(parents=True, exist_ok=True)
CLEAN.mkdir(parents=True, exist_ok=True)

ICARUS = os.environ.get("ICARUS_BIN", "icarus")

# (pdb_id, auth_chain, tag)
TARGETS = [
    # Ultra-giant ~4,500 aa: RNF213 (Mouse vs Human / states)
    ("9T8H", "B", "9T8H_B"),   # Mouse RNF213 maltoheptaose (3.00A, ~4534 aa)
    ("9G09", "A", "9G09_A"),   # Human RNF213 + IpaH2.5 (3.40A, ~4529 aa)
    ("8S24", "A", "8S24_A"),   # Human RNF213 apo (3.00A, ~4387 aa)
    # Ultra-giant ~4,300 aa: RyR1 closed vs open & RyR1 vs IP3R1
    ("7M6A", "A", "7M6A_A"),   # Rabbit RyR1 closed (3.36A, ~4306 aa)
    ("7M6L", "A", "7M6L_A"),   # Rabbit RyR1 open (3.98A, ~4299 aa)
    ("7TDG", "A", "7TDG_A"),   # Rabbit RyR1 inactivated (3.80A, ~4134 aa)
    ("7TDH", "A", "7TDH_A"),   # Rabbit RyR1 open (4.00A, ~4165 aa)
    ("8EAR", "A", "8EAR_A"),   # Rat IP3R1 Ca2+/IP3/ATP (3.50A, ~2389 aa)
    ("7LHF", "A", "7LHF_A"),   # Rat IP3R1 apo (2.96A, ~2300 aa)
    # Giant ~3,600-3,800 aa: DNA-PKcs states & PIKK remote homologs (Tra1/ATM)
    ("7OTP", "A", "7OTP_A"),   # Human DNA-PKcs ATPgS monomer (3.40A, ~3656 aa)
    ("7SU3", "A", "7SU3_A"),   # Human DNA-PK complex VII (3.30A, ~3802 aa)
    ("5LUQ", "A", "5LUQ_A"),   # Human DNA-PKcs X-ray apo (4.30A, ~3725 aa)
    ("7NFC", "A", "7NFC_A"),   # Human DNA-PKcs NHEJ dimer (4.14A, ~3557 aa)
    ("6T9I", "T", "6T9I_T"),   # Yeast Tra1/TRRAP SAGA (3.90A, ~3513 aa)
    ("7NI5", "A", "7NI5_A"),   # Human ATM kinase (2.78A, ~2791 aa)
    # Giant ~2,850-3,050 aa: Dynein heavy chain powerstroke & cross-species
    ("4RH7", "A", "4RH7_A"),   # Human Dynein-2 pre-powerstroke ADP.Vi (3.41A, ~3005 aa)
    ("3VKG", "A", "3VKG_A"),   # Dictyostelium Dynein-1 post-powerstroke (2.81A, ~2853 aa)
    ("7Z8G", "A", "7Z8G_A"),   # Human Dynein-1 motor domain (3.52A, ~3047 aa)
    ("8FDT", "A", "8FDT_A"),   # Human Dynein-1 LIS1 ATP-Vi (3.20A, ~2736 aa)
    # Giant ~1,800-2,300 aa: PRP8 / FASN / LRRK2 / Piezo1-2
    ("6QDV", "A", "6QDV_A"),   # Human PRP8 (3.30A, ~2250 aa)
    ("5LJ3", "A", "5LJ3_A"),   # Yeast PRP8 (3.80A, ~1922 aa)
    ("2VZ8", "A", "2VZ8_A"),   # Pig FASN apo (3.22A, ~2004 aa)
    ("2VZ9", "A", "2VZ9_A"),   # Pig FASN + NADP (3.30A, ~2086 aa)
    ("7LHW", "A", "7LHW_A"),   # Human LRRK2 inactive monomer (3.70A, ~1813 aa)
    ("8FO9", "A", "8FO9_A"),   # Human LRRK2 Rab29-bound active (3.48A, ~2289 aa)
    ("6KG7", "A", "6KG7_A"),   # Mouse Piezo2 (3.80A, ~1817 aa)
    ("7WLT", "A", "7WLT_A"),   # Mouse Piezo1 curved (3.46A, ~1353 aa)
    ("7WLU", "A", "7WLU_A"),   # Mouse Piezo1 flattened (6.81A, ~1498 aa)
    # ~1,500 aa cross-kingdom: RNA Pol I / II vs Bacterial RNAP beta'
    ("5M5W", "A", "5M5W_A"),   # Yeast RNA Pol I RPA190 (3.80A, ~1493 aa)
    ("6GMH", "A", "6GMH_A"),   # Human RNA Pol II RPB1 (3.10A, ~1441 aa)
    ("5TJG", "D", "5TJG_D"),   # Thermus aquaticus RNAP beta' (2.60A, ~1475 aa)
]

AA3 = {
    "ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
    "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL",
    "MSE","SEC","PYL",
}

def download_cif(pdb_id):
    dst = RAW / f"{pdb_id}.cif.gz"
    if dst.exists() and dst.stat().st_size > 1000:
        return dst
    url = f"https://files.rcsb.org/download/{pdb_id}.cif.gz"
    print(f"Downloading {pdb_id}...", flush=True)
    subprocess.run(["curl", "-fsSL", "--connect-timeout", "10", "--max-time", "60", "-o", str(dst), url], check=True)
    return dst

def parse_cif_line(line):
    """Fast mmCIF _atom_site tokenizer handling single/double quotes."""
    line = line.strip()
    if "'" not in line and '"' not in line:
        return line.split()
    out = []
    n = len(line)
    i = 0
    while i < n:
        while i < n and line[i] in " \t":
            i += 1
        if i >= n:
            break
        if line[i] in ("'", '"'):
            q = line[i]
            i += 1
            j = i
            while j < n and not (line[j] == q and (j + 1 == n or line[j + 1] in " \t")):
                j += 1
            out.append(line[i:j])
            i = j + 1
        else:
            j = i
            while j < n and line[j] not in " \t":
                j += 1
            out.append(line[i:j])
            i = j
    return out

def extract_clean_chain_pdb(cif_gz, chain_id, out_pdb):
    """Extract clean single-chain standard PDB (backbone + sidechain heavy atoms,
    standard AA only, altloc '.'/'?'/'A', model 1, chain A, sequential serials 1..N,
    original auth_seq_id if <=9999 and positive, dropping duplicate atoms per residue).
    Returns (n_ca, n_atoms, res_min, res_max).
    """
    cols = {}
    in_atom_loop = False
    col_idx = 0
    atoms_out = []
    seen_res_atom = set()
    ca_residues = set()
    res_nums = []

    with gzip.open(cif_gz, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("loop_"):
                in_atom_loop = False
                cols = {}
                col_idx = 0
                continue
            if line.startswith("_atom_site."):
                in_atom_loop = True
                cols[line.strip().split()[0]] = col_idx
                col_idx += 1
                continue
            if in_atom_loop:
                if line.startswith("#") or line.startswith("_") or line.startswith("loop_"):
                    if atoms_out:
                        break
                    in_atom_loop = False
                    continue
                if not (line.startswith("ATOM") or line.startswith("HETATM")):
                    continue
                toks = parse_cif_line(line)
                if len(toks) < len(cols):
                    continue
                group = toks[cols["_atom_site.group_PDB"]]
                # check model 1
                if "_atom_site.pdbx_PDB_model_num" in cols:
                    if toks[cols["_atom_site.pdbx_PDB_model_num"]] not in ("1", ".", "?"):
                        continue
                ch = toks[cols["_atom_site.auth_asym_id"]]
                if ch != chain_id:
                    continue
                resname = toks[cols["_atom_site.auth_comp_id"]]
                if resname not in AA3:
                    continue
                if group == "HETATM" and resname != "MSE":
                    continue
                if resname == "MSE":
                    resname = "MET"
                alt = toks[cols["_atom_site.label_alt_id"]]
                if alt not in (".", "?", "A", "1"):
                    continue
                elem = toks[cols["_atom_site.type_symbol"]]
                if elem in ("H", "D"):
                    continue
                atom_name = toks[cols["_atom_site.label_atom_id"]]
                if resname == "MET" and atom_name == "SE":
                    atom_name = "SD"
                    elem = "S"
                seq_s = toks[cols["_atom_site.auth_seq_id"]]
                try:
                    seq_i = int(seq_s)
                except ValueError:
                    continue
                icode = toks[cols.get("_atom_site.pdbx_PDB_ins_code", -1)] if "_atom_site.pdbx_PDB_ins_code" in cols else "."
                icode = " " if icode in (".", "?", "") else icode[0]
                if seq_i < -999 or seq_i > 9999:
                    continue
                key = (seq_i, icode, atom_name)
                if key in seen_res_atom:
                    continue
                seen_res_atom.add(key)
                x = float(toks[cols["_atom_site.Cartn_x"]])
                y = float(toks[cols["_atom_site.Cartn_y"]])
                z = float(toks[cols["_atom_site.Cartn_z"]])
                occ = 1.0
                bfac = 0.0
                if "_atom_site.B_iso_or_equiv" in cols:
                    try:
                        bfac = float(toks[cols["_atom_site.B_iso_or_equiv"]])
                    except ValueError:
                        bfac = 0.0
                atoms_out.append((atom_name, resname, seq_i, icode, x, y, z, occ, bfac, elem))
                if atom_name == "CA":
                    ca_residues.add((seq_i, icode))
                    res_nums.append(seq_i)

    # Keep only residues that actually have a CA atom (cleanest for all aligners!)
    atoms_out = [a for a in atoms_out if (a[2], a[3]) in ca_residues]
    # Check if total atoms > 99999; if so, keep backbone N, CA, C, O, CB only (still <= 25,000 atoms!)
    backbone_only = False
    if len(atoms_out) > 99000:
        atoms_out = [a for a in atoms_out if a[0] in ("N", "CA", "C", "O", "CB")]
        backbone_only = True

    with open(out_pdb, "w") as out:
        for idx, (aname, rname, seq_i, icode, x, y, z, occ, bfac, elem) in enumerate(atoms_out, 1):
            if len(aname) < 4:
                aname_fmt = f" {aname:<3s}"
            else:
                aname_fmt = f"{aname[:4]:4s}"
            out.write(
                f"ATOM  {idx:5d} {aname_fmt} {rname:>3s} A{seq_i:4d}{icode}   "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{min(max(bfac, 0.0), 999.99):6.2f}          {elem:>2s}  \n"
            )
        out.write("END\n")
    return len(ca_residues), len(atoms_out), min(res_nums) if res_nums else 0, max(res_nums) if res_nums else 0, backbone_only

info = {}
for pdb_id, ch, tag in TARGETS:
    cif = download_cif(pdb_id)
    out_pdb = CLEAN / f"{tag}.pdb"
    if not out_pdb.exists():
        nca, nat, rmin, rmax, bb = extract_clean_chain_pdb(cif, ch, out_pdb)
    else:
        # count quickly
        nca = sum(1 for l in open(out_pdb) if l.startswith("ATOM") and l[12:16] == " CA ")
        nat = sum(1 for l in open(out_pdb) if l.startswith("ATOM"))
        rmin, rmax, bb = 0, 0, False
    info[tag] = (nca, nat, out_pdb)
    print(f"  {tag:8s}: {nca:4d} CA, {nat:5d} atoms (res {rmin}-{rmax}{' BB-only' if bb else ''})", flush=True)

PAIRS = [
    ("RNF213 Mouse vs Human",           "9T8H_B", "9G09_A"),
    ("RNF213 Mouse vs Human apo",       "9T8H_B", "8S24_A"),
    ("RyR1 Closed vs Open (7M6A/L)",    "7M6A_A", "7M6L_A"),
    ("RyR1 Inact vs Open (7TDG/H)",     "7TDG_A", "7TDH_A"),
    ("RyR1 vs IP3R1 (Ca2+ channels)",   "7M6A_A", "8EAR_A"),
    ("DNA-PKcs ATPgS vs Complex VII",   "7OTP_A", "7SU3_A"),
    ("DNA-PKcs Xray vs Complex VII",    "5LUQ_A", "7SU3_A"),
    ("DNA-PKcs ATPgS vs NHEJ dimer",    "7OTP_A", "7NFC_A"),
    ("DNA-PKcs vs Yeast Tra1/TRRAP",    "7SU3_A", "6T9I_T"),
    ("DNA-PKcs vs ATM (PIKKs)",         "7SU3_A", "7NI5_A"),
    ("Dynein-2 pre vs Dicty post",      "4RH7_A", "3VKG_A"),
    ("Dynein-1 vs Dynein-2",            "7Z8G_A", "4RH7_A"),
    ("Dynein-1 LIS1 vs Dicty post",     "8FDT_A", "3VKG_A"),
    ("Human vs Yeast PRP8",             "6QDV_A", "5LJ3_A"),
    ("FASN apo vs NADP",                "2VZ8_A", "2VZ9_A"),
    ("LRRK2 inactive vs active Rab29",  "7LHW_A", "8FO9_A"),
    ("Piezo2 vs Piezo1 flattened",      "6KG7_A", "7WLU_A"),
    ("Piezo1 curved vs flattened",      "7WLT_A", "7WLU_A"),
    ("Yeast Pol I vs T.aq RNAP beta'",  "5M5W_A", "5TJG_D"),
    ("Human Pol II vs T.aq RNAP beta'", "6GMH_A", "5TJG_D"),
]

print("\n=== ICARUS2 PROBE RESULTS ===")
print(f"{'Pair':34s} {'Lq':>5s} {'Lt':>5s} {'TMrig':>6s} {'TMflx':>6s} {'dTM':>6s} {'B':>2s} {'Naln':>5s} {'RMSD':>5s} {'E-val':>9s} {'ms':>7s}")
for label, q, t in PAIRS:
    qp, tp = str(info[q][2]), str(info[t][2])
    r = subprocess.run([ICARUS, "align", qp, tp, "--tsv"], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"{label:34s} ERR: {r.stderr.strip()[:60]}")
        continue
    lines = [l for l in r.stdout.strip().split("\n") if l]
    hdr = lines[0].split("\t")
    rec = dict(zip(hdr, lines[1].split("\t")))
    tm_r = float(rec.get("tm_rigid", rec.get("tm_score_rigid", 0)))
    tm_f = float(rec.get("tm_flex", rec.get("tm_score", 0)))
    dtm = tm_f - tm_r
    nb = rec.get("n_bodies", "?")
    naln = rec.get("n_aligned", "?")
    rmsd = rec.get("rmsd_core", rec.get("rmsd", "?"))
    ev = rec.get("evalue", "?")
    ms = rec.get("ms", "?")
    print(f"{label:34s} {info[q][0]:5d} {info[t][0]:5d} {tm_r:6.3f} {tm_f:6.3f} {dtm:+6.3f} {nb:>2s} {naln:>5s} {rmsd:>5s} {ev:>9s} {ms:>7s}", flush=True)
    if label == PAIRS[0][0]:
        print("   (TSV cols:", ",".join(hdr), ")", flush=True)
