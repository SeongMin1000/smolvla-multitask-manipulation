#!/usr/bin/env bash
# Open a fresh scene with latest-only50 / remaining0.2 / assumed120ms. No hardware.
set -euo pipefail
SIM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
SIM_PYTHON="${SIM_PYTHON:-${HOME}/miniconda3/envs/flowvla/bin/python}"
export PYTHONPATH="${SIM_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export UV_NO_CACHE=1
export MUJOCO_GL="${MUJOCO_GL:-glfw}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
uv run --no-project --python "${SIM_PYTHON}" python \
  -m lerobot.grad_project.simulation.viewer \
  --config "${SIM_ROOT}/project/config/simulation/so101_dataset_v1.json" \
  --control async --chunk-size-threshold 0.2 --latency-ms 120 "$@"
