#!/usr/bin/env bash
set -eu
export PYTHONPATH=/home/eslab/lerobot/src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_DATASETS_CACHE=/tmp/panda_rgb_150_loadercheck/datasets
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export NUMBA_CACHE_DIR=/tmp/numba-five-block MPLCONFIGDIR=/tmp/mpl-five-block
work=var/diagnostics/panda_rgb150_paired_50k
pids=()
for shard in 0 1; do
  for task in slot stack; do
    /home/eslab/miniconda3/envs/flowvla/bin/python -u "$work/evaluate_50k.py" "$task" "$shard" > "$work/$task-$shard.log" 2>&1 &
    pids+=("$!")
  done
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
