#!/usr/bin/env bash
# User-authorized local Expert-only 150k baseline. No upload or deletion.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UV_NO_CACHE=1 OMP_NUM_THREADS=2 MUJOCO_GL=egl
export NUMBA_CACHE_DIR=/tmp/numba-five-block MPLCONFIGDIR=/tmp/mpl-five-block
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run_root=var/custom_goal_pair/expert_baseline_150k_seed20261118
trap 'code=$?; if ((code != 0)); then printf "FAILED exit=%s; see train.log\n" "$code" > "$run_root/queue_failed.txt"; fi' EXIT
uv run --no-project --python /home/eslab/miniconda3/envs/flowvla/bin/python python \
    -m lerobot.grad_project.training.train_five_block_baseline \
    --output "$run_root" --wait-for-verification "$@"
