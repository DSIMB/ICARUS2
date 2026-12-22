# ICARUS2

[![CI](https://github.com/DSIMB/ICARUS2/actions/workflows/ci.yml/badge.svg)](https://github.com/DSIMB/ICARUS2/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/DSIMB/ICARUS2)](https://github.com/DSIMB/ICARUS2/releases/latest)
[![License: GPL v3 or later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/github/1501891421.svg)](https://doi.org/10.5281/zenodo.25542764)


ICARUS2 compares protein structures that bend, swap their domains, or start at another place in the same fold. It cuts one protein into compact pieces, lets each piece move on its own, and keeps a cut only when it improves the fit more than chance would. The same program aligns two structures, searches a database, aligns a whole family and compares protein complexes.

## Install

```bash
curl -fsSL https://github.com/DSIMB/ICARUS2/releases/latest/download/install.sh | sh
```

This works on Linux and macOS, on Intel, AMD and ARM processors, and on Windows inside WSL. The script looks at your system, processor, C library and NVIDIA driver, downloads the build made for them, checks it, and puts one file, `icarus`, in `~/.local/bin` (typically under 10 seconds on a standard desktop; compiling from source with Cargo takes 1 to 2 minutes). If your shell does not look for programs there, the script adds the folder to its start-up file. You do not need to be root, and there is nothing else to install. Run the same line again to update.

You can also [use ICARUS2 in your browser](https://www.dsimb.inserm.fr/ICARUS2), or [install it by hand or from source](https://github.com/DSIMB/ICARUS2/wiki/Installation).

## How it compares

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/overview-dark.png">
  <img src="docs/figures/overview-light.png" alt="Scores of ICARUS2 and of the other programs on 22 benchmarks, in four groups: aligning two structures, searching a database, aligning a family and comparing complexes. ICARUS2 is first, or not significantly different from the first, in every row.">
</picture>

Each row is a benchmark and each dot a program. ICARUS2 comes first, or shows no significant difference with the first (≈), in every row. To read the rows:

- ICARUS2 ran with its default settings in every row, except the two rows with a star (`--method star`). All six database searches are strictly pairwise without family-tree reranking so every program is compared on equal footing (`--exhaustive` all-pairs search without a tree is within 1 point on the first five rows and reaches 75 % on Swiss-Prot).
- Optional [family-tree reranking](https://github.com/DSIMB/ICARUS2/wiki/Family-trees) (`icarus cluster`) is a general UPGMA post-processing layer that lifts every tested structural aligner by +2 to +18 points across domain benchmarks, and can also be applied directly to Foldseek, LoL-align, DALI, TM-align or KPAX score tables via `icarus cluster --from-scores` and `icarus rerank`. With each aligner using its own tree, ICARUS2 reaches 91 % on unseen PDB folds (+1.8 to +2.2 points over tree-reranked LoL-align) and 50 % on SCOPe folds (+2.2 points over tree-reranked TM-align and +6.2 points over tree-reranked LoL-align), while trailing tree-reranked LoL-align slightly on whole AlphaFold chains (84.4 against 84.7-85.4 %).
- In the row "Moving subunits", ICARUS2 may move groups of subunits apart, and the other programs keep each complex in one piece.
- At the foot of the panels, 20 ms is the median on the RIPC pairs, among the seven programs that we timed on them (Reseek was not, and is faster). On SCOPe folds, default pairwise ICARUS2 finds 3.1× as many fold relatives as Foldseek (34 against 11 %; exhaustive 33 %). On Swiss-Prot (546,223 models), default pairwise ICARUS2 reaches 72 % against 64 % for LoL-align (+8.4 points) at slightly lower CPU time (187 vs 193 CPU-seconds per query) and 37 % less memory (4.1 vs 6.5 GB), while `--fast` matches LoL-align statistically (66 vs 64 %) in 6.3× less CPU time (30.7 CPU-seconds). The factor of 54 was measured on 100 pairs of complexes.

Other programs are ahead in some cases:

- Foldseek and Reseek are faster. On Swiss-Prot, Foldseek needs a tenth of the CPU time of `icarus search --fast`, and finds fewer relatives (59 % against 66 %, and 72 % at the default level).
- On sets of domains, `icarus search --fast` needs a quarter or less of LoL-align's CPU time and finds slightly fewer relatives (71 against 74 % on SCOPe40, 82 against 84 % on PDB domains of unseen folds; default ICARUS2 is faster and ahead on both). On whole AlphaFold chains (`AF-test-2k`), LoL-align has a slightly higher mean (82.7 against 82.1 % pairwise, not significant; 84.7-85.4 against 84.4 % when both use a family tree). On Swiss-Prot, lowering LoL-align's candidate cap to 2,000 halves its CPU time relative to default ICARUS2 at lower sensitivity (93 vs 187 CPU-seconds, 60 vs 72 %).
- TM-align with its `-cp` option is slightly better on synthetic circular permutations (90 against 87 %).
- Flexible FATCAT and flexible KPAX keep the units of repeat proteins in order more often (90 and 88 against 85 %).

The [benchmarks page](https://github.com/DSIMB/ICARUS2/wiki/Benchmarks) has every set and every program, with the conditions of each test.

## First steps

Structures can be files (PDB or mmCIF, also gzipped), PDB ids, or UniProt accessions, for which ICARUS2 takes the model of the AlphaFold Database.

```bash
# Two structures: here the open and closed states of adenylate kinase
icarus align 4AKE 1AKE

# The same for your files, with the superposed PDB, a PyMOL script, FASTA and JSON
icarus align query.pdb target.cif.gz -o results/

# One protein against a folder of structures, or against a database made from it
icarus search query.pdb structures/
icarus createdb structures/ mydb.icdb
icarus search query.pdb mydb.icdb -o hits.tsv

# A family of structures
icarus msa family/ -o alignment/

# Two complexes, or one complex against a folder of them
icarus multimer open.cif closed.cif
icarus multimer query.cif complexes/ -o hits.tsv
```

In a clone of this repository, you can verify an installation offline in a few seconds on the bundled test structures:

```bash
# Single pair (<0.1 s on a desktop): concanavalin A (237 aa) vs pea lectin (228 aa), a circular permutation
icarus align tests/data/d1nls__.pdb tests/data/d2bqpa_.pdb --tsv
# Expected values: tm_flex=0.9095, tm_rigid=0.4897, tm_conn=0.8785, n_bodies=2,
#   n_aligned=217, n_core=213, rmsd_core=1.14, seq_id=0.423, evalue=6.51e-04, evalue_conn=7.51e-15, prob=0.9999

# Full offline smoke test (<5 s): runs align, createdb, search (--fast, default, --exhaustive), cluster, msa and multimer
scripts/smoke_test.sh
# Expected last line: all good
```

Three things to know before reading the results:

- To decide whether two proteins are related, read the homology score, `prob`. The hits of a search come in its order, or in the order of `tree` when the database has a family tree. `tm_flex` says how well two related proteins superpose. Unrelated proteins reach 0.43 in the median, because small pieces always fit somewhere.
- With AlphaFold models, add `--min-plddt 70` to `align` and `createdb`, so that disordered regions do not count.
- `icarus search` has three levels. On 32 threads, 99 proteins took 1 second each against the 546,223 models of Swiss-Prot with `--fast`, and 6 seconds each at the default level. The first search takes longer, because the index has to be read from the disk. `--exhaustive` aligns every structure and suits databases of up to some ten thousand structures.

## What it does differently

![The SH3 and SH2 domains of ABL1 and CRKL, in opposite orders along the two chains. As one rigid body, only SH2 is superposed. ICARUS2 superposes both.](docs/figures/example-swapped-domains.png)

Most programs move a protein as one rigid body and follow the order of its sequence. Here they can place one of the two domains and leave the other 35 Å away. ICARUS2 proceeds in three steps:

1. It divides the protein into Protein Units, compact pieces with many contacts inside and few outside.
2. It looks for the best place of every unit, and of every group of neighbouring units, on the other structure.
3. It assembles units in any order. Each additional rigid body has to gain more than a piece of its size gains by chance on unrelated proteins.

Proteins that need no cut stay in one piece, and the rigid alignment is always given next to the flexible one. In a search, proteins are ranked by how likely they are to be related, according to a model learned on 19,574 domains of the PDB.

## Large jobs

```bash
# A proteome, from the archive of the AlphaFold Database as it was downloaded
icarus createdb UP000005640_9606_HUMAN_v6.tar human.icdb --min-plddt 70

# Once: its family tree, which helps to rank the hits of later searches
icarus cluster human.icdb

# Or build and apply a family tree directly from any aligner's score table (Foldseek, LoL-align, DALI, TM-align, KPAX)
icarus cluster --from-scores foldseek_all_vs_all.m8.gz --no-header --score-col 11 --floor 0.0 -o foldseek.ict
icarus rerank foldseek_hits.m8.gz foldseek.ict --no-header --score-col 11 -o foldseek_reranked.m8

# Many queries at once; add ICARUS_GPU=1 to use NVIDIA GPUs, with the same results
icarus search queries.icdb human.icdb -o hits.tsv
ICARUS_GPU=1 icarus search queries.icdb human.icdb -o hits.tsv
```

An interrupted search continues where it stopped when you type the same command again. Searches and multiple alignments can be [shared between machines](https://github.com/DSIMB/ICARUS2/wiki/GPUs-and-clusters).

## Pre-computed data and benchmark archive

Precomputed databases, indexes, family trees, Protein Unit boundary tables, family alignments and all-against-all searches are available at **[https://www.dsimb.inserm.fr/ICARUS2/downloads](https://www.dsimb.inserm.fr/ICARUS2/downloads)** (with SHA-256 checksums in `SHA256SUMS`):

- **49 indexed and tree-clustered monomer databases** (`7,022,165` structures: the full PDB with `549,380` chains, AlphaFold DB v6 Swiss-Prot with `546,223` models, `BFVD v3` with `5,402,308` viral structures in `445,078` families, and `46` reference proteomes with `524,254` models), plus **`250,651` PDB biological assemblies** (`.icdb`, `.icx`, `.ict`, `.icm`), ready for local `icarus search`, `icarus msa` and `icarus multimer` runs;
- **Precomputed all-against-all searches, Protein Unit tables and family alignments** across the PDB, Swiss-Prot, `BFVD v3` and the 46 reference proteomes (`140` search archives covering `2.56 million` unique query-database searches at default sensitivity with family-tree ranking, `49` Protein Unit boundary tables and `48` family alignment archives).

Frozen **benchmark datasets and evaluation records** (structure sets with structural annotations and SHA-256 checksums, specification of the pre-registered evaluation, raw outputs of all compared programs, anti-leakage and evaluation logs, tables of consensus metafolds, leave-out splits, and value tables of all figures and tables) are archived on **Zenodo** (see *Data availability* in the manuscript) and pair directly with the scripts in [`paper/`](paper/README.md) that reproduce every data figure (excluding live web-server screenshots), Source Data workbook, and table of the manuscript.

## Documentation

- [Align two structures](https://github.com/DSIMB/ICARUS2/wiki/Align-two-structures), and the modes for domains inside longer proteins
- [Search a database](https://github.com/DSIMB/ICARUS2/wiki/Search-a-database), and its [family tree](https://github.com/DSIMB/ICARUS2/wiki/Family-trees)
- [Align a family](https://github.com/DSIMB/ICARUS2/wiki/Align-a-family)
- [Compare complexes](https://github.com/DSIMB/ICARUS2/wiki/Compare-complexes)
- [Scores and files](https://github.com/DSIMB/ICARUS2/wiki/Scores-and-files), with every column and format in [docs/OUTPUT.md](docs/OUTPUT.md)
- [GPUs and clusters](https://github.com/DSIMB/ICARUS2/wiki/GPUs-and-clusters)
- [Frequently asked questions](https://github.com/DSIMB/ICARUS2/wiki/FAQ)

The [web server](https://www.dsimb.inserm.fr/ICARUS2) runs the same version across the 49 monomer databases (`7,022,165` structures: the PDB, Swiss-Prot, `BFVD v3` and 46 proteomes) and `250,651` PDB biological assemblies, with instant lookup of precomputed searches and programmatic access for scripts and AI assistants ([REST API](https://www.dsimb.inserm.fr/ICARUS2/api) and [MCP server](https://www.dsimb.inserm.fr/ICARUS2/api/mcp) exposing 12 tools).

## Citation

In preparation

## Previous work:

> Cretin G, Périn C, Zimmermann N, Galochkina T, Gelly J-C. ICARUS: flexible protein structural alignment based on Protein Units. *Bioinformatics* 39, btad459 (2023). https://doi.org/10.1093/bioinformatics/btad459

ICARUS2 is developed by the DSIMB team (Université Paris Cité, Université de La Réunion, Inserm, EFS) and distributed under the [GNU GPL, version 3 or later](LICENSE). It builds on the work listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Questions and bug reports are welcome in the [issues](https://github.com/DSIMB/ICARUS2/issues).
