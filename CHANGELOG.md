# Changes

## 2.21.0

First public release of ICARUS2, a new program that replaces [ICARUS](https://github.com/DSIMB/ICARUS) (2023).

- `icarus align`: flexible alignment of two structures, with hinges, swapped domains and circular permutations found
  without being asked for.
- `icarus search`: one structure or many against a database, at three levels (`--fast`, the default, `--exhaustive`),
  with E-values and a learned homology score.
- `icarus cluster` and `icarus rerank`: build a family tree of a database (or from any aligner's pairwise score table
  via `--from-scores`) and rerank search hits against it.
- `icarus msa`: multiple alignment, from a few structures to 100,000.
- `icarus multimer`: alignment of complexes, the motions of their subunits, and search in a database of complexes.
- One file to install, for Linux and macOS on Intel, AMD and ARM processors. Searches can use NVIDIA GPUs.
