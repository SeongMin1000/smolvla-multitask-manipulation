#!/usr/bin/env bash
# Fresh-base long baseline; same data and per-task exposure at paired checkpoints.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 MUJOCO_GL=egl
export LIBERO_CONFIG_PATH="${PWD}/var/libero/setup_check/config"
export NUMBA_CACHE_DIR=/tmp/numba-libero MPLCONFIGDIR=/tmp/mpl-libero
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export UV_NO_CACHE=1 OMP_NUM_THREADS=2
task_python=/home/eslab/miniconda3/envs/flowvla/bin/python
run_root=var/libero90_pair/long_baseline_seed20261116
mkdir -p "$run_root"
trap 'code=$?; if ((code != 0)); then echo "Queue failed with exit $code" > "$run_root/queue_failed.txt"; fi' EXIT

run_one() {
    local mode="$1" steps="$2" save_every="$3" warmup="$4" eval_tasks="$5"
    printf 'training %s target=%s\n' "$mode" "$steps" > "$run_root/queue_status.txt"
    if [[ ! -f "$run_root/$mode/complete.json" ]]; then
        uv run --no-project --python "$task_python" python \
            -m lerobot.grad_project.training.train_libero_pair \
            --mode "$mode" --steps "$steps" --save-every "$save_every" --warmup "$warmup" \
            --lr 2e-5 --seed 20261116 --output "$run_root/$mode" > "$run_root/${mode}_train.log" 2>&1
    fi
    local step step_string
    for ((step=save_every; step<=steps; step+=save_every)); do
        step_string=$(printf '%06d' "$step")
        printf 'evaluating %s checkpoint=%s\n' "$mode" "$step_string" > "$run_root/queue_status.txt"
        if [[ ! -f "$run_root/${mode}_eval_${step_string}/summary.json" ]]; then
            uv run --no-project --python "$task_python" python \
                -m lerobot.grad_project.simulation.evaluate_libero_pair \
                --checkpoint "$run_root/$mode/checkpoints/$step_string/pretrained_model" \
                --output "$run_root/${mode}_eval_${step_string}" --tasks "$eval_tasks" \
                --episodes 10 --init-start 0 --max-steps 400 \
                > "$run_root/${mode}_eval_${step_string}.log" 2>&1
        fi
    done
}

run_one A 10000 2500 1000 A
run_one B 10000 2500 1000 B
run_one joint 20000 5000 2000 both
date --iso-8601=seconds > "$run_root/queue_complete.txt"
echo complete > "$run_root/queue_status.txt"
