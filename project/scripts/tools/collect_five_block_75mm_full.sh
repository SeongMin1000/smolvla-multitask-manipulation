#!/usr/bin/env bash
# Local collection/conversion only. Resumable; no training, upload, or source deletion.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_CACHE=1 MUJOCO_GL=egl NUMBA_CACHE_DIR=/tmp/numba-five-block
export MPLCONFIGDIR=/tmp/mpl-five-block OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_CACHE=/tmp/five-block-hf-cache
SIM_PYTHON="${SIM_PYTHON:-${HOME}/miniconda3/envs/flowvla/bin/python}"
RUN=(uv run --no-project --python "$SIM_PYTHON" python)
SCENARIO=var/custom_goal_pair/scenarios_fixed_order_75mm_138ep
RAW=var/custom_goal_pair/collection_75mm_276
CONVERTED=var/custom_goal_pair/lerobot_75mm_276
STATE=var/custom_goal_pair/collection_75mm_276.status
trap 'printf "ERROR exit=%s; see collection_75mm_276.log\n" "$?" > "$STATE"' ERR
printf 'COLLECTING_PILOT\n' > "$STATE"
resume=()
if [[ -e "$RAW/protocol.json" ]]; then resume=(--resume); fi
# See both tasks early; then continue the same immutable protocol to all138/task.
code=0
"${RUN[@]}" -m lerobot.grad_project.simulation.collect_grid_scenarios \
  --scenario-dir "$SCENARIO" --output "$RAW" --physics-gate --max-attempts 3 \
  --image-size 512 --episodes 1 2 "${resume[@]}" || code=$?
if [[ $code -ne 0 && $code -ne 2 ]]; then exit "$code"; fi
printf 'COLLECTING_FULL\n' > "$STATE"
code=0
"${RUN[@]}" -m lerobot.grad_project.simulation.collect_grid_scenarios \
  --scenario-dir "$SCENARIO" --output "$RAW" --physics-gate --max-attempts 3 \
  --image-size 512 --resume || code=$?
if [[ $code -eq 2 ]]; then
  printf 'INCOMPLETE: exhausted attempts remain; see progress.json. No incomplete dataset promoted.\n' > "$STATE"
  exit 2
fi
if [[ $code -ne 0 ]]; then exit "$code"; fi
printf 'VERIFYING_RAW\n' > "$STATE"
"${RUN[@]}" -m lerobot.grad_project.simulation.verify_five_block_demos "$RAW" --skip-replay
# Every accepted rendered trajectory was already compared byte-for-byte to the physics gate.
printf 'CHECKING_CONVERSION_SPACE\n' > "$STATE"
"${RUN[@]}" - "$RAW" <<'PY'
import json, shutil, sys
from pathlib import Path
root=Path(sys.argv[1])
files=json.loads((root/'accepted.json').read_text())
# Pilot ratio ~0.65; reserve0.85x accepted HDF5 plus20GiB for conversion.
needed=sum((root/name).stat().st_size for name in files)*.85+20*1024**3
if shutil.disk_usage(root).free < needed:
    raise SystemExit('Insufficient reserved space for conversion; raw collection preserved')
PY
printf 'CONVERTING\n' > "$STATE"
"${RUN[@]}" -m lerobot.grad_project.simulation.convert_five_block_to_lerobot \
  --source "$RAW" --output "$CONVERTED" --repo-id local/five_block_75mm_276
printf 'VERIFYING_CONVERSION\n' > "$STATE"
"${RUN[@]}" -m lerobot.grad_project.simulation.verify_five_block_conversion "$CONVERTED"
printf 'COMPLETE: 276 successful episodes collected, converted, and verified locally.\n' > "$STATE"
