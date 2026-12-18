# Third-party notices

ICARUS2 is distributed under the GNU General Public License v3.0 or later ([LICENSE](LICENSE)). It contains or builds on
the work below. The licences of the Rust crates linked into the binaries are in `THIRD_PARTY_LICENSES.html`, in each
release archive.

## Protein Peeling (`src/peeling/`)

A Rust reimplementation of the Protein Peeling algorithm of [SWORD2](https://github.com/DSIMB/SWORD2), reduced to what
ICARUS2 needs. SWORD2 is under CeCILL-2.1, whose article 5.3.4 allows redistribution under the GNU GPL.

- Cretin, G., Galochkina, T., Vander Meersche, Y., de Brevern, A. G., Postic, G., & Gelly, J.-C. (2022). SWORD2:
  hierarchical analysis of protein 3D structures. *Nucleic Acids Research*, 50(W1), W732-W738.
- Gelly, J.-C., de Brevern, A. G., & Hazout, S. (2006). 'Protein Peeling': an approach for splitting a 3D protein
  structure into compact fragments. *Bioinformatics*, 22(2), 129-133.

## Secondary structure (`src/dssp/`)

Written for ICARUS2 from the published definitions of hydrogen bonds and secondary structure, without code from other
implementations.

- Kabsch, W., & Sander, C. (1983). Dictionary of protein secondary structure: pattern recognition of hydrogen-bonded and
  geometrical features. *Biopolymers*, 22(12), 2577-2637.

## NVIDIA cuda-oxide (`vendor/cuda-oxide/`)

The crates `cuda-core`, `cuda-bindings` and `cuda-core-derive` 0.5.0, copied unchanged from
[NVlabs/cuda-oxide](https://github.com/NVlabs/cuda-oxide) (commit `023f2ac3b842ff9b7e8aca501998899bcd81efca`), under the
Apache License 2.0 ([vendor/cuda-oxide/LICENSE](vendor/cuda-oxide/LICENSE)). Only the GPU build contains them.

## mimalloc

The static Linux builds contain Microsoft's [mimalloc](https://github.com/microsoft/mimalloc) memory allocator, under the
MIT licence.
