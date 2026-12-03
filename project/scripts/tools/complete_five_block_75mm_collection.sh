#!/usr/bin/env bash
# Recover last8slot scenarios; stack supplement is collected independently first.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_CACHE=1 MUJOCO_GL=egl NUMBA_CACHE_DIR=/tmp/numba-five-block
export MPLCONFIGDIR=/tmp/mpl-five-block OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_CACHE=/tmp/five-block-hf-cache
SIM_PYTHON="${SIM_PYTHON:-${HOME}/miniconda3/envs/flowvla/bin/python}"
RUN=(uv run --no-project --python "$SIM_PYTHON" python)
BASE=var/custom_goal_pair
FINAL_SLOT="$BASE/collection_75mm_slot_final"
MERGED="$BASE/collection_75mm_276_completed"
CONVERTED="$BASE/lerobot_75mm_276"
STATE="$BASE/collection_75mm_final.status"
trap 'printf "ERROR exit=%s; see collection_75mm_final.log\n" "$?" > "$STATE"' ERR
printf 'COLLECTING_LAST_SLOT_8\n' > "$STATE"
resume=()
if [[ -e "$FINAL_SLOT/protocol.json" ]]; then resume=(--resume); fi
code=0
"${RUN[@]}" -m lerobot.grad_project.simulation.collect_grid_scenarios \
  --scenario-dir "$BASE/scenarios_fixed_order_75mm_138ep" \
  --output "$FINAL_SLOT" --missing-from "$BASE/collection_75mm_supplement" \
  --physics-gate --grasp-yaw-degrees -90 --grasp-yaw-zones Z01 Z02 \
  --slot-placement-yaw-degrees 90 --max-attempts 8 --image-size 512 \
  --tasks slot --episodes 36 43 44 67 81 91 108 130 "${resume[@]}" || code=$?
if [[ $code -eq 2 ]]; then
  printf 'INCOMPLETE: remaining slot scenarios; successful data preserved.\n' > "$STATE"
  exit 2
fi
if [[ $code -ne 0 ]]; then exit "$code"; fi
printf 'MERGING_ACCEPTED\n' > "$STATE"
"${RUN[@]}" -m lerobot.grad_project.simulation.merge_five_block_collections \
  --sources "$BASE/collection_75mm_276" "$BASE/collection_75mm_supplement" \
  "$BASE/collection_75mm_stack_supplement" "$FINAL_SLOT" --output "$MERGED"
printf 'VERIFYING_RAW\n' > "$STATE"
"${RUN[@]}" -m lerobot.grad_project.simulation.verify_five_block_demos "$MERGED" --skip-replay
printf 'CHECKING_CONVERSION_SPACE\n' > "$STATE"
"${RUN[@]}" - "$MERGED" <<'PY'
import json, shutil, sys
from pathlib import Path
root=Path(sys.argv[1])
files=json.loads((root/'accepted.json').read_text())
needed=sum((root/name).stat().st_size for name in files)*.85+20*1024**3
if shutil.disk_usage(root).free < needed:
    raise SystemExit('Insufficient conversion space; complete raw collection preserved')
PY
printf 'CONVERTING\n' > "$STATE"
"${RUN[@]}" -m lerobot.grad_project.simulation.convert_five_block_to_lerobot \
  --source "$MERGED" --output "$CONVERTED" --repo-id local/five_block_75mm_276
printf 'VERIFYING_CONVERSION\n' > "$STATE"
"${RUN[@]}" -m lerobot.grad_project.simulation.verify_five_block_conversion "$CONVERTED"
printf 'COMPLETE: 276 successful episodes collected, converted, verified locally.\n' > "$STATE"
