# ICARUS2

[![CI](https://github.com/DSIMB/ICARUS2/actions/workflows/ci.yml/badge.svg)](https://github.com/DSIMB/ICARUS2/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/DSIMB/ICARUS2)](https://github.com/DSIMB/ICARUS2/releases/latest)
[![License: GPL v3 or later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)

ICARUS2 compares protein structures that bend, swap their domains, or start at another place in the same fold. It cuts one protein into compact pieces, lets each piece move on its own, and keeps a cut only when it improves the fit more than chance would. The same program aligns two structures, searches a database, aligns a whole family and compares protein complexes.

## Install

```bash
curl -fsSL https://github.com/DSIMB/ICARUS2/releases/latest/download/install.sh | sh
```

This works on Linux and macOS, on Intel, AMD and ARM processors, and on Windows inside WSL. The script looks at your system, processor, C library and NVIDIA driver, downloads the build made for them, checks it, and puts one file, `icarus`, in `~/.local/bin`. If your shell does not look for programs there, the script adds the folder to its start-up file. You do not need to be root, and there is nothing else to install. Run the same line again to update.

You can also [use ICARUS2 in your browser](https://dsimb.inserm.fr/ICARUS2), or [install it by hand or from source](https://github.com/DSIMB/ICARUS2/wiki/Installation).

## How it compares

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/overview-dark.png">
  <img src="docs/figures/overview-light.png" alt="Scores of ICARUS2 and of the other programs on 22 benchmarks, in four groups: aligning two structures, searching a database, aligning a family and comparing complexes. ICARUS2 is first, or not significantly different from the first, in every row.">
</picture>

Each row is a benchmark and each dot a program. ICARUS2 comes first, or shows no significant difference with the first (≈), in every row. To read the rows:

- ICARUS2 ran with its default settings, except in the searches and in the two rows with a star, which use `--method star`.
- In the searches, the filled dots combine `--exhaustive` with the [family tree](https://github.com/DSIMB/ICARUS2/wiki/Family-trees) of the database, and the hollow dots are the default level without it. The default level with the tree comes close to the filled dots: 91, 85, 84, 84 and 49 % in the first five rows. The Swiss-Prot row is the default level without a tree, drawn hollow (with a tree, 73 %).
- In the first five rows of the searches, the queries belong to the database and to its tree. With queries that the tree has never seen, it still adds 1.5 to 11 points.
- In the row "Moving subunits", ICARUS2 may move groups of subunits apart, and the other programs keep each complex in one piece.
- At the foot of the panels, 20 ms is the median on the RIPC pairs, among the seven programs that we timed on them (Reseek was not, and is faster). The third of the CPU time of LoL-align was measured on Swiss-Prot, and the factor of 54 on 100 pairs of complexes.

Other programs are ahead in some cases:

- Foldseek and Reseek are faster. On Swiss-Prot, Foldseek needs a tenth of the CPU time of `icarus search --fast`, and finds fewer relatives (59 % against 66 %, and 72 % at the default level).
- LoL-align needs half the CPU time of the default level on Swiss-Prot, and finds 60 % of the relatives. `--fast` needs a third of LoL-align's time there and finds more (66 %). On sets of domains it needs a quarter or less, and finds slightly less (71 against 74 % on SCOPe40, 82 against 84 % on PDB domains of unseen folds).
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

# Many queries at once; add ICARUS_GPU=1 to use NVIDIA GPUs, with the same results
icarus search queries.icdb human.icdb -o hits.tsv
ICARUS_GPU=1 icarus search queries.icdb human.icdb -o hits.tsv
```

An interrupted search continues where it stopped when you type the same command again. Searches and multiple alignments can be [shared between machines](https://github.com/DSIMB/ICARUS2/wiki/GPUs-and-clusters).

## Pre-computed data

We will provide all-against-all comparisons of the AlphaFold Database and the ESM Atlas, with the databases and search indexes, so that you do not have to compute them. The links will appear here.

## Documentation

- [Align two structures](https://github.com/DSIMB/ICARUS2/wiki/Align-two-structures), and the modes for domains inside longer proteins
- [Search a database](https://github.com/DSIMB/ICARUS2/wiki/Search-a-database), and its [family tree](https://github.com/DSIMB/ICARUS2/wiki/Family-trees)
- [Align a family](https://github.com/DSIMB/ICARUS2/wiki/Align-a-family)
- [Compare complexes](https://github.com/DSIMB/ICARUS2/wiki/Compare-complexes)
- [Scores and files](https://github.com/DSIMB/ICARUS2/wiki/Scores-and-files), with every column and format in [docs/OUTPUT.md](docs/OUTPUT.md)
- [GPUs and clusters](https://github.com/DSIMB/ICARUS2/wiki/GPUs-and-clusters)
- [Frequently asked questions](https://github.com/DSIMB/ICARUS2/wiki/FAQ)

The [web server](https://dsimb.inserm.fr/ICARUS2) runs the same version. It searches the PDB, Swiss-Prot and 46 proteomes, and can be called from scripts and AI assistants ([API](https://www.dsimb.inserm.fr/ICARUS2/api)).

## Citation

An article on ICARUS2, "Universal proteome-scale protein structure alignment with ICARUS2", is in preparation. Until it is published, please cite:

> Cretin G, Périn C, Zimmermann N, Galochkina T, Gelly J-C. ICARUS: flexible protein structural alignment based on Protein Units. *Bioinformatics* 39, btad459 (2023). https://doi.org/10.1093/bioinformatics/btad459

ICARUS2 is developed by the DSIMB team (Université Paris Cité, Université de La Réunion, Inserm, EFS) and distributed under the [GNU GPL, version 3 or later](LICENSE). It builds on the work listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Questions and bug reports are welcome in the [issues](https://github.com/DSIMB/ICARUS2/issues).
