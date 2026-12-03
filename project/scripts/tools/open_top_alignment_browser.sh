#!/usr/bin/env bash
# Initial-frame-only Top camera editor, with per-episode block layouts.
set -euo pipefail
SIM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
SIM_PYTHON="${SIM_PYTHON:-${HOME}/miniconda3/envs/flowvla/bin/python}"
export PYTHONPATH="${SIM_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=osmesa
export UV_NO_CACHE=1
uv run --no-project --python "${SIM_PYTHON}" python \
  -m lerobot.grad_project.simulation.align_wrist_camera \
  --camera top --port 8878 \
  --config "${SIM_ROOT}/var/sim/top_browser_alignment_20261105/starting_config.json" \
  --scene "${SIM_ROOT}/var/sim/base_left5mm_20261105/scene.xml" \
  --references "${SIM_ROOT}/var/sim/top_browser_alignment_20261105/references.json" \
  --output-dir "${SIM_ROOT}/var/sim/top_browser_alignment_20261105/edits" "$@"
