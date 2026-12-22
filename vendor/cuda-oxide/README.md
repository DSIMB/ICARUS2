# `cuda-core`, `cuda-bindings`, `cuda-core-derive` (vendored)

Host-side CUDA crates used by the optional `gpu` feature of ICARUS2 (`src/gpu.rs`), copied unchanged from NVIDIA's [`cuda-oxide`](https://github.com/NVlabs/cuda-oxide) repository (commit `023f2ac3b842ff9b7e8aca501998899bcd81efca`, v0.5.0).

* **License:** Apache-2.0 ([`LICENSE`](LICENSE)).
* **Default CPU builds** (`cargo build --release`) do not compile any of these crates and do not require CUDA or `libclang`.
* **GPU builds** (`cargo build --release --features gpu`) run `bindgen` against `cuda.h` and `curand.h` from a **CUDA 13.0+** toolkit (`CUDA_TOOLKIT_PATH` or `CUDA_HOME`) and load `libcuda` dynamically at runtime (NVIDIA driver 580+).
