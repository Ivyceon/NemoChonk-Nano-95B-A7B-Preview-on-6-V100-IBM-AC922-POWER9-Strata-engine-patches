#!/usr/bin/env bash
# Build strata-nemochonk for Volta (sm_70).
# Usage: scripts/build-v100.sh /path/to/strata   (default: current directory)
set -euo pipefail

ROOT="${1:-.}"
ENGINE="$ROOT/engine/src/nemochonk"
BUILD="${BUILD_DIR:-$ROOT/build-nemochonk}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"
JOBS="${JOBS:-$(nproc)}"

export PATH="$CUDA_HOME/bin:$PATH"
if [ ! -x "$CUDA_HOME/bin/nvcc" ]; then
  echo "nvcc not found at $CUDA_HOME/bin/nvcc (set CUDA_HOME)" >&2
  exit 1
fi

cmake -S "$ENGINE" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc"

cmake --build "$BUILD" -j "$JOBS"

echo
echo "Built:"
echo "  $BUILD/strata-nemochonk"
echo "  $BUILD/nc_unit_test"
