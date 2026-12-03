#!/usr/bin/env bash
# Rebuild offline MuJoCo figures and expert post-grasp replay; no robot connection.
set -euo pipefail
SIM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
SIM_PYTHON="${SIM_PYTHON:-${HOME}/miniconda3/envs/flowvla/bin/python}"
SIM_OBSERVATIONS="${SIM_OBSERVATIONS:-${SIM_ROOT}/var/sim/so101_rebuild_20261030}"
SIM_OUTPUT_DIR="${SIM_OUTPUT_DIR:-${SIM_ROOT}/var/sim/so101_dataset_$(date +%Y%m%d_%H%M%S)}"
export PYTHONPATH="${SIM_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export UV_NO_CACHE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled
uv run --no-project --python "${SIM_PYTHON}" python \
  -m lerobot.grad_project.simulation.rebuild \
  --config "${SIM_ROOT}/project/config/simulation/so101_dataset_v1.json" \
  --observations "${SIM_OBSERVATIONS}" \
  --output-dir "${SIM_OUTPUT_DIR}" \
  --replay-episode 745 --start-in-hand "$@"
