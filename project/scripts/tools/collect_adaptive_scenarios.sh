#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
export MUJOCO_GL=egl
export NUMBA_CACHE_DIR=/tmp/numba-five-block
export OMP_NUM_THREADS=2
export UV_NO_CACHE=1
uv run --no-project --python /home/eslab/miniconda3/envs/flowvla/bin/python python -u \
  -m lerobot.grad_project.simulation.collect_adaptive_scenarios "$@"
