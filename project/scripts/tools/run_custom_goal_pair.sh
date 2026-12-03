#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export NUMBA_CACHE_DIR=/tmp/numba-custom-goal-pair
export MPLCONFIGDIR=/tmp/mpl-custom-goal-pair
export OMP_NUM_THREADS=2
export UV_NO_CACHE=1
SIM_PYTHON="${SIM_PYTHON:-${HOME}/miniconda3/envs/flowvla/bin/python}"
uv run --no-project --python "$SIM_PYTHON" python \
  -m lerobot.grad_project.simulation.collect_custom_goal_pair "$@"
