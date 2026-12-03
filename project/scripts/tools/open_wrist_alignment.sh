#!/usr/bin/env bash
# Local wrist camera overlay editor; no robot hardware or policy inference.
set -euo pipefail
SIM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
SIM_PYTHON="${SIM_PYTHON:-${HOME}/miniconda3/envs/flowvla/bin/python}"
export PYTHONPATH="${SIM_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=osmesa
export UV_NO_CACHE=1
uv run --no-project --python "${SIM_PYTHON}" python \
  -m lerobot.grad_project.simulation.align_wrist_camera \
  --config "${SIM_ROOT}/var/sim/manual_friction05_return_20261104/config.json" \
  --scene "${SIM_ROOT}/var/sim/manual_friction05_return_20261104/scene.xml" \
  --frames "${SIM_ROOT}/var/sim/grasp_state_geometry_check_20261103" \
  --plan "${SIM_ROOT}/var/sim/grasp_friction_sweep_20261103/plan.json" \
  --output-dir "${SIM_ROOT}/var/sim/wrist_alignment_20261104/edits" "$@"
