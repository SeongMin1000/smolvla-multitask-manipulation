#!/usr/bin/env bash
# Matched 755 ablation: keep the 30k LR schedule, compare at step 20k.
set -Eeuo pipefail

LEROBOT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON_BIN="/home/eslab/miniconda3/envs/lerobot/bin/python"
RUN_NAME="smolvla_865base_rwfm755_masked575_samecolor_pcgrad_OFF_expertonly_20k_seed42"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/sda1/lerobot_experiments/$RUN_NAME}"
BASE_POLICY="/home/eslab/.cache/huggingface/hub/models--eslab1234--smolvla_multitask_5blocks_v3_865ep_trimmed_from575_285k_fullft_lr1e5_150k/snapshots/eb236b515e2cc0e1e8d479d455aa733ec9eaaca9"

cd "$LEROBOT_ROOT"
if [[ -e "$OUTPUT_DIR/experiment_manifest.json" ]]; then
    echo "Existing experiment at $OUTPUT_DIR; refusing to overwrite." >&2
    exit 1
fi
mkdir -p "$OUTPUT_DIR/source"
if (( $(df --output=avail -B1 "$OUTPUT_DIR" | tail -1) < 10000000000 )); then
    echo "At least 10 GB of free space is required for four checkpoints." >&2
    exit 1
fi
cp project/scripts/train/train_smolvla_rwfm_pcgrad_combined.py "$OUTPUT_DIR/source/"
cp project/scripts/train/train_smolvla_same_color_pcgrad.py "$OUTPUT_DIR/source/"

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$LEROBOT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

args=(
    --base-policy "$BASE_POLICY"
    --general-dataset eslab1234/smolvla_rwfm_general_masked575_topgrasp_755ep_v1
    --task1-dataset eslab1234/smolvla_task1_hil_575_285k_v4_120ep_trimmed_merged
    --task2-dataset eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged
    --job-name "$RUN_NAME" --output-dir "$OUTPUT_DIR"
    --steps 30000 --stop-after-step 20000 --save-freq 5000 --log-freq 20
    --lr 1e-6 --final-lr 3e-7 --warmup-steps 300 --grad-clip-norm 10
    --general-batch-size 32 --hil-interval 3 --temperature 1 --chunk-size 50
    --pcgrad-interval 2 --microbatch-per-task 16 --micro-batch-size 8
    --general-gradient-weight 1 --pcgrad-gradient-weight 1
    --general-anchor-projection false --paired-fm-randomness true
    --use-pcgrad false --seed 42 --resume false --device cuda
    --use-wandb false --push-to-hub false
)

"$PYTHON_BIN" - "$OUTPUT_DIR" "$BASE_POLICY" "${args[@]}" <<'PY'
import hashlib, json, pathlib, subprocess, sys
import torch
out = pathlib.Path(sys.argv[1])
def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()
files = list((out / 'source').glob('*.py'))
files += [pathlib.Path(sys.argv[2]) / 'model.safetensors']
roots = [pathlib.Path('eslab1234/smolvla_rwfm_general_masked575_topgrasp_755ep_v1')]
roots += [pathlib.Path('/home/eslab/.cache/huggingface/lerobot/eslab1234') / name for name in
          ['smolvla_task1_hil_575_285k_v4_120ep_trimmed_merged',
           'smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged']]
for root in roots:
    files.extend((root / 'meta').rglob('*.json'))
manifest = {
    'argv': sys.argv[3:], 'base_checkpoint': sys.argv[2],
    'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
    'torch': torch.__version__, 'cuda': torch.version.cuda,
    'source_and_metadata_sha256': {str(p): sha(p) for p in files},
    'reference_on': 'outputs/train/smolvla_865base_rwfm755_masked575_samecolor_pcgrad_expertonly_30k/checkpoints/020000',
    'schedule_steps': 30000, 'stop_step': 20000,
    'note': 'OFF skips projection only; placement losses and cadence remain enabled. Single seed comparison.'
}
(out / 'experiment_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
PY

exec "$PYTHON_BIN" "$OUTPUT_DIR/source/train_smolvla_rwfm_pcgrad_combined.py" "${args[@]}"
