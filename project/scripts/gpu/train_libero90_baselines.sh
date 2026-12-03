#!/usr/bin/env bash
# First baseline stage: matched per-task sample exposure, one training seed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export MUJOCO_GL=egl
export LIBERO_CONFIG_PATH="${PWD}/var/libero/setup_check/config"
export NUMBA_CACHE_DIR=/tmp/numba-libero MPLCONFIGDIR=/tmp/mpl-libero
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export UV_NO_CACHE=1 OMP_NUM_THREADS=2
task_python=/home/eslab/miniconda3/envs/flowvla/bin/python
run_root=var/libero90_pair/baseline_seed20261116
mkdir -p "$run_root"
test -f var/libero90_pair/pilot_evaluation/summary.json

run_one() {
    local mode="$1" steps="$2" save_every="$3" warmup="$4" eval_tasks="$5"
    if [[ ! -f "$run_root/$mode/complete.json" ]]; then
        uv run --no-project --python "$task_python" python \
            -m lerobot.grad_project.training.train_libero_pair \
            --mode "$mode" --steps "$steps" --save-every "$save_every" --warmup "$warmup" \
            --output "$run_root/$mode" > "$run_root/${mode}_train.log" 2>&1
    fi
    local step_string
    step_string=$(printf '%06d' "$steps")
    if [[ ! -f "$run_root/${mode}_eval/summary.json" ]]; then
        uv run --no-project --python "$task_python" python \
            -m lerobot.grad_project.simulation.evaluate_libero_pair \
            --checkpoint "$run_root/$mode/checkpoints/$step_string/pretrained_model" \
            --output "$run_root/${mode}_eval" --tasks "$eval_tasks" --episodes 10 \
            > "$run_root/${mode}_eval.log" 2>&1
    fi
}

run_one A 2500 1250 250 A
run_one B 2500 1250 250 B
run_one joint 5000 2500 500 both
date --iso-8601=seconds > "$run_root/queue_complete.txt"
