#!/usr/bin/env bash
# SFEM (CUDA), LibTorch and the spike on Alps, under $1, from a login node:
#
#   uenv run --view=default prgenv-gnu/24.11:v2 -- spikes/ml/scripts/setup_alps.sh $SCRATCH/sfem-ml
#
# The first build of SFEM takes hours: keep it alive with nohup. Not while a job runs from it.
set -euo pipefail

SPIKE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
SFEM="$(cd "$SPIKE/../.." && pwd -P)"
WORK="${1:?usage: setup_alps.sh work-directory}"
JOBS="${JOBS:-24}"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd -P)"

# The wheel for the CUDA major version of the uenv: SFEM and LibTorch share the driver's context.
[[ -x "$WORK/venv/bin/python" ]] || python3 -m venv "$WORK/venv"
"$WORK/venv/bin/python" -c 'import torch' 2>/dev/null ||
    "$WORK/venv/bin/pip" install -q torch==2.14.1 numpy --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
TORCH="$("$WORK/venv/bin/python" -c 'import torch; print(torch.__path__[0])')"

cmake -S "$SFEM" -B "$WORK/build-sfem" -DCMAKE_BUILD_TYPE=Release -DSFEM_ENABLE_OPENMP=ON \
    -DSFEM_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 \
    -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_C_COMPILER=mpicc -DCMAKE_CUDA_HOST_COMPILER="$(which mpicxx)" \
    -DSFEM_ENABLE_MINIMAL=ON -DSFEM_ENABLE_SCCD=OFF -DSFEM_ENABLE_NCCL=OFF -DCMAKE_INSTALL_PREFIX="$WORK/install-sfem"
cmake --build "$WORK/build-sfem" -j "$JOBS" --target install
cmake -S "$SPIKE" -B "$WORK/build-ml" -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_C_COMPILER=mpicc \
    -DCMAKE_CUDA_HOST_COMPILER="$(which mpicxx)" \
    -DSFEM_DIR="$WORK/install-sfem/lib/cmake" -DTorch_DIR="$TORCH/share/cmake/Torch"
cmake --build "$WORK/build-ml" -j "$JOBS"
