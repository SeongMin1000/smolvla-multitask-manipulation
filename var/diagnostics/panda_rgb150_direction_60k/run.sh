#!/usr/bin/env bash
set -eu
export PYTHONPATH=/home/eslab/lerobot/src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_DATASETS_CACHE=/tmp/panda_rgb_150_loadercheck/datasets
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export NUMBA_CACHE_DIR=/tmp/numba-five-block MPLCONFIGDIR=/tmp/mpl-five-block
here=var/diagnostics/panda_rgb150_direction_60k
py=/home/eslab/miniconda3/envs/flowvla/bin/python
pids=()
start_shard() {
  for task in slot stack; do
    "$py" -u var/diagnostics/panda_rgb150_direction_50k/trace.py "$task" "$1" 60000 "$here" >> "$here/$task-$1.log" 2>&1 &
    pids+=("$!")
  done
}
start_shard 0
failed=0
bash var/diagnostics/panda_rgb150_phase_checkpoints/run.sh 60000 >> "$here/probe.log" 2>&1 || failed=1
start_shard 1
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
