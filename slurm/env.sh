#!/bin/bash
# Source inside an ARM allocation. Never share Dynamics' environment or its caches.
set -euo pipefail
umask 077
cd "${PLG_GROUPS_STORAGE:?}/plgguseby/plgkaem/inv-inductive"
export RUNTIME="${SCRATCH:?}/inv-inductive"
export UV_CACHE_DIR="$RUNTIME/cache/uv" HF_HOME="$RUNTIME/cache/hf" PIP_CACHE_DIR="$RUNTIME/cache/pip"
export TORCH_HOME="$RUNTIME/cache/torch" XDG_CACHE_HOME="$RUNTIME/cache/xdg" CUDA_CACHE_PATH="$RUNTIME/cache/cuda"
export UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR="$RUNTIME/python" PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
[[ "$(uname -m)" == aarch64 ]] || { echo "ARM allocation required" >&2; exit 1; }
module load GCCcore/14.3.0
module load Python/3.12.13
export PATH="$PWD/private/tooling/bin:$PATH"
mkdir -p "$RUNTIME/cache" "$RUNTIME/tmp"
export TMPDIR="$RUNTIME/tmp"
