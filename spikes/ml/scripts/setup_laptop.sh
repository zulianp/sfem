#!/usr/bin/env bash
# SFEM, LibTorch and the spike on a Mac (Apple silicon), under $1 (default: ../sfem-workspace/ml
# beside the repository). Run again to rebuild what changed; not while a training runs from it.
set -euo pipefail

SPIKE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
SFEM="$(cd "$SPIKE/../.." && pwd -P)"
WORK="${1:-$SFEM/../sfem-workspace/ml}"
OMP="$(brew --prefix libomp)"
JOBS="${JOBS:-6}"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd -P)"

# LibTorch comes with the Python wheel, which has the Metal backend.
[[ -x "$WORK/venv/bin/python" ]] || python3 -m venv "$WORK/venv"
"$WORK/venv/bin/python" -c 'import torch' 2>/dev/null || "$WORK/venv/bin/pip" install -q torch numpy
TORCH="$("$WORK/venv/bin/python" -c 'import torch; print(torch.__path__[0])')"

# One OpenMP runtime per process: the wheel's copy gives way to the one SFEM links (kept beside it).
if [[ ! -L "$TORCH/lib/libomp.dylib" ]]; then
    mv "$TORCH/lib/libomp.dylib" "$TORCH/lib/libomp.dylib.wheel"
    ln -s "$OMP/lib/libomp.dylib" "$TORCH/lib/libomp.dylib"
fi

cmake -S "$SFEM" -B "$WORK/build-sfem" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSFEM_ENABLE_OPENMP=ON -DOPENMP_DIR="$OMP" \
    -DSFEM_ENABLE_MINIMAL=ON -DSFEM_ENABLE_SCCD=OFF -DCMAKE_INSTALL_PREFIX="$WORK/install-sfem"
cmake --build "$WORK/build-sfem" -j "$JOBS" --target install
cmake -S "$SPIKE" -B "$WORK/build-ml" -G Ninja -DSFEM_DIR="$WORK/install-sfem/lib/cmake" \
    -DTorch_DIR="$TORCH/share/cmake/Torch" -DOpenMP_ROOT="$OMP"
cmake --build "$WORK/build-ml" -j "$JOBS"
(cd "$WORK" && build-ml/ml_test)  # it writes its trace where it runs
