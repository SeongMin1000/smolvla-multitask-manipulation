#!/usr/bin/env bash
set -eu
export PYTHONPATH=/home/eslab/lerobot/src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_DATASETS_CACHE=/tmp/panda_rgb_150_loadercheck/datasets TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/panda-rgb-plot-mpl
work=/home/eslab/lerobot/var/diagnostics/panda_rgb150_phase_checkpoints
py=/home/eslab/miniconda3/envs/flowvla/bin/python
for ckpt in "$@"; do
  folder=$(printf '%06d' "$ckpt")
  if [[ "$ckpt" == 100000 ]]; then
    until [[ -s /mnt/sda1/lerobot_experiments/panda_rgb150_expert_only_100k_20261130/checkpoints/100000/hybrid.safetensors && -s "$work/050000/combined.csv" ]]; do sleep 60; done
  fi
  if [[ ! -s "$work/$folder/combined.csv" ]]; then
    "$py" -u "$work/measure.py" "$ckpt" >> "$work/$folder.log" 2>&1
  fi
done
"$py" "$work/report.py"
