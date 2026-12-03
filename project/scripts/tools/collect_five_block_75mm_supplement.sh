#!/usr/bin/env bash
# Preserve original221; recover55, merge with hardlinks, convert and audit locally.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_CACHE=1 MUJOCO_GL=egl NUMBA_CACHE_DIR=/tmp/numba-five-block
export MPLCONFIGDIR=/tmp/mpl-five-block OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_CACHE=/tmp/five-block-hf-cache
SIM_PYTHON="${SIM_PYTHON:-${HOME}/miniconda3/envs/flowvla/bin/python}"
RUN=(uv run --no-project --python "$SIM_PYTHON" python)
PARENT=var/custom_goal_pair/collection_75mm_276
SUPPLEMENT=var/custom_goal_pair/collection_75mm_supplement
STACK_SUPPLEMENT=var/custom_goal_pair/collection_75mm_stack_supplement
MERGED=var/custom_goal_pair/collection_75mm_276_completed
CONVERTED=var/custom_goal_pair/lerobot_75mm_276
STATE=var/custom_goal_pair/collection_75mm_supplement.status
trap 'printf "ERROR exit=%s; see collection_75mm_supplement.log\n" "$?" > "$STATE"' ERR
printf 'COLLECTING_MISSING_55\n' > "$STATE"
episodes=()
for ((ep=1; ep<=138; ep++)); do
  if [[ $ep -ne 102 && $ep -ne 137 ]]; then episodes+=("$ep"); fi
done
resume=()
if [[ -e "$SUPPLEMENT/protocol.json" ]]; then resume=(--resume); fi
code=0
"${RUN[@]}" -m lerobot.grad_project.simulation.collect_grid_scenarios \
  --scenario-dir var/custom_goal_pair/scenarios_fixed_order_75mm_138ep \
  --output "$SUPPLEMENT" --missing-from "$PARENT" --physics-gate \
  --grasp-yaw-degrees -90 --grasp-yaw-zones Z01 Z02 --max-attempts 8 \
  --image-size 512 --episodes "${episodes[@]}" "${resume[@]}" || code=$?
if [[ $code -eq 2 ]]; then
  printf 'INCOMPLETE: missing scenarios remain; originals and new successes preserved.\n' > "$STATE"
  exit 2
fi
if [[ $code -ne 0 ]]; then exit "$code"; fi
printf 'COLLECTING_MISSING_STACK_2\n' > "$STATE"
resume=()
if [[ -e "$STACK_SUPPLEMENT/protocol.json" ]]; then resume=(--resume); fi
code=0
"${RUN[@]}" -m lerobot.grad_project.simulation.collect_grid_scenarios \
  --scenario-dir var/custom_goal_pair/scenarios_fixed_order_75mm_138ep \
  --output "$STACK_SUPPLEMENT" --missing-from "$PARENT" --physics-gate \
  --grasp-yaw-degrees -90 --grasp-yaw-zones Z09 Z10 --max-attempts 8 \
  --image-size 512 --tasks stack --episodes 102 137 "${resume[@]}" || code=$?
if [[ $code -eq 2 ]]; then
  printf 'INCOMPLETE: stack supplement missing; all successes preserved.\n' > "$STATE"
  exit 2
fi
if [[ $code -ne 0 ]]; then exit "$code"; fi
printf 'MERGING_ACCEPTED\n' > "$STATE"
"${RUN[@]}" -m lerobot.grad_project.simulation.merge_five_block_collections \
  --sources "$PARENT" "$SUPPLEMENT" "$STACK_SUPPLEMENT" --output "$MERGED"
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
