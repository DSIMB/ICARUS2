#!/usr/bin/env bash
# Rebuild ICARUS2's GPU kernels (`crates/gpu_refine`) for every NVIDIA architecture from
# Turing (sm_75) to Blackwell (sm_100, sm_120) and embed them into `src/gpu_refine.fatbin`.
#
# Note: Pre-built `src/gpu_refine.fatbin` and `src/gpu_refine.ptx` are already committed to the
# repository, so users building `cargo build --release --features gpu` do NOT need to run this script.
#
# Design guarantees for bit-exact CPU/GPU equivalence:
# 1. Compiled once to PTX targeting sm_75 with `--no-fmad` (disables fused multiply-add contraction so
#    every IEEE-754 float/double operation preserves its exact CPU rounding).
# 2. Verified automatically to contain zero `fma`, `.approx`, or `.ftz` instructions.
# 3. Ahead-of-time compiled via `ptxas --fmad=false -O3` into native cubins for:
#      sm_75  (Turing: RTX 20xx, T4)
#      sm_80  (Ampere: A100, A30)
#      sm_86  (Ampere: RTX 30xx, RTX A2000–A6000)
#      sm_89  (Ada Lovelace: RTX 40xx, L4, L40S)
#      sm_90  (Hopper: H100, H200, GH200)
#      sm_100 (Blackwell datacenter: B100, B200, GB200)
#      sm_120 (Blackwell consumer/workstation: RTX 50xx)
#    plus embedded PTX fallback for future NVIDIA architectures.
#
# Prerequisites:
#   - NVIDIA `cargo-oxide` (https://github.com/NVlabs/cuda-oxide) + its custom rustup toolchain (`1.99.1` in `crates/gpu_refine/rust-toolchain.toml`) + LLVM/Clang 21 (`CUDA_OXIDE_LLC`)
#   - CUDA 13.0+ Toolkit (`ptxas` and `fatbinary` on PATH)
#
# Usage:
#   bash scripts/build_kernels.sh [prof]
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
if [ -n "${OUT:-}" ]; then
    out=$OUT
    mkdir -p "$out"
else
    out=$(mktemp -d)
    trap 'rm -rf "$out"' EXIT
fi

feat=""
if [ "${1:-}" = "prof" ]; then
    feat="--features prof"
fi

cd "$repo/crates/gpu_refine"
# shellcheck disable=SC2086 # (no argument at all without `prof`)
cargo oxide build --arch sm_75 --no-fmad $feat

ptx="gpu_refine.ptx"
if grep -q -E 'fma|\.approx|\.ftz' "$ptx"; then
    echo "error: generated PTX contains fma, approximate, or flush-to-zero instructions — refused" >&2
    exit 1
fi

imgs=()
for a in 75 80 86 89 90 100 120; do
    ptxas -arch="sm_$a" --fmad=false -O3 "$ptx" -o "$out/sm_$a.cubin"
    imgs+=("--image3=kind=elf,sm=$a,file=$out/sm_$a.cubin")
done

fatbinary --create="$out/gpu_refine.fatbin" -64 "${imgs[@]}" "--image3=kind=ptx,sm=75,file=$ptx"
cp "$ptx" "$repo/src/gpu_refine.ptx"
cp "$out/gpu_refine.fatbin" "$repo/src/gpu_refine.fatbin"

echo "Wrote src/gpu_refine.ptx and src/gpu_refine.fatbin ($(wc -c < "$out/gpu_refine.fatbin") bytes)"
