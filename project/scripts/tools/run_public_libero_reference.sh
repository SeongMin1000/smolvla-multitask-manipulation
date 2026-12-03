#!/usr/bin/env bash
# Default is CPU preparation only. Explicit `run` is required for GPU rollout.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
mode="${1:-prepare}"
if [[ $# -gt 0 ]]; then shift; fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_CACHE=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export NUMBA_CACHE_DIR=/tmp/numba-libero MPLCONFIGDIR=/tmp/mpl-libero
if [[ "$mode" == prepare ]]; then export CUDA_VISIBLE_DEVICES=""; fi
exec uv run --no-project --python /home/eslab/miniconda3/envs/flowvla/bin/python \
  python -m lerobot.grad_project.simulation.public_libero_reference "$mode" "$@"
