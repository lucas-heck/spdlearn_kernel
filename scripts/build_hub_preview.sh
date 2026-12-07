#!/usr/bin/env bash
# Build one local HF CUDA variant from this checkout in a clean staging directory.
# Pass CMAKE_ARGS="-DBUILD_ALL_SUPPORTED_ARCHS=ON" to target all supported GPU archs;
# by default kernel-builder targets the local CUDA device's compute capability.
set -euo pipefail

output_dir=$(realpath -m "${1:?usage: build_hub_preview.sh NEW_OUTPUT_DIRECTORY}")
if [[ -e "$output_dir" ]]; then
  echo "Output already exists: $output_dir" >&2
  exit 1
fi

PYTHON="${PYTHON:-python}"
KERNEL_BUILDER="${KERNEL_BUILDER:-kernel-builder}"
[[ "$PYTHON" == */* ]] && PYTHON=$(realpath -s "$PYTHON")
[[ "$KERNEL_BUILDER" == */* ]] && KERNEL_BUILDER=$(realpath -s "$KERNEL_BUILDER")
if ! "$KERNEL_BUILDER" create-pyproject --help >/dev/null 2>&1; then
  echo "kernel-builder with create-pyproject is required on PATH (or set KERNEL_BUILDER)." >&2
  exit 1
fi

root=$(cd "$(dirname "$0")/.." && pwd)
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT

mkdir -p "$stage/src/spdlearn_kernel/csrc"
cp "$root/build.toml" "$stage/"
cp "$root/src/spdlearn_kernel/csrc/cusolver.cu" "$stage/src/spdlearn_kernel/csrc/"
cp -r "$root/torch-ext" "$stage/"
find "$stage/torch-ext" \( -name "__pycache__" -o -name "*.py[co]" \) -exec rm -rf {} +

cd "$stage"
"$KERNEL_BUILDER" create-pyproject .
"$PYTHON" setup.py build_kernel
if "$KERNEL_BUILDER" hash --help >/dev/null 2>&1; then
  "$KERNEL_BUILDER" hash .
fi

mkdir -p "$output_dir"
cp -r build "$root/LICENSE" "$output_dir/"
