#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_HOME:-/home/eslab/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_DATASETS_CACHE="${PWD}/var/libero/datasets_cache"
export MPLCONFIGDIR=/tmp/mpl-libero
export UV_NO_CACHE=1
export OMP_NUM_THREADS=2
uv run --no-project --python /home/eslab/miniconda3/envs/flowvla/bin/python \
    python -m lerobot.grad_project.simulation.libero_policy_check
