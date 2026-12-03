#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
export MUJOCO_GL=egl
export MPLCONFIGDIR=/tmp/mpl-libero
export NUMBA_CACHE_DIR=/tmp/numba-libero
export UV_NO_CACHE=1
export OMP_NUM_THREADS=2
uv run --no-project --python /home/eslab/miniconda3/envs/flowvla/bin/python \
    python -m lerobot.grad_project.simulation.libero_setup_check "$@"
