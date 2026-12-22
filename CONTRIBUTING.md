# Contributing

Questions, bug reports and ideas are welcome in the [issues](https://github.com/DSIMB/ICARUS2/issues). For a wrong
result, please attach the structures (or their PDB ids or UniProt accessions), the command, and `icarus --version`.

## Building and testing

You need [Rust](https://rustup.rs) 1.89 or later and a C compiler.

```bash
cargo build --release               # target/release/icarus
cargo test --lib                    # unit tests, with debug assertions
cargo test --profile testfast       # every test, optimised (a few minutes)
cargo fmt --all
cargo clippy --all-targets -- -D warnings
scripts/smoke_test.sh target/release/icarus
```

CI runs these on Linux and macOS, on Intel and ARM processors, for every pull request.

Changes to the alignment or to its scores should say what they change in the results: the tests compare scores to the
last printed digit, so a change that alters them needs new reference values and a reason.

## The GPU build

`cargo build --release --features gpu` needs the CUDA 13 headers and libclang, as the
[installation page](https://github.com/DSIMB/ICARUS2/wiki/Installation) explains. `ICARUS_GPU=check` computes every GPU
result on the processor too and compares the two bit by bit.

The kernels are in `crates/gpu_refine`, compiled in advance into `src/gpu_refine.fatbin`. After changing them, rebuild
that file with `scripts/build_kernels.sh`.

## Making a release

1. Set the version in `Cargo.toml`, run `cargo check` to update `Cargo.lock`, and describe the changes in
   `CHANGELOG.md`.
2. Push a tag `vX.Y.Z`. The release workflow builds and tests the eight binaries, tries the installer with them, and
   publishes them with their checksums and signed proofs of origin.
