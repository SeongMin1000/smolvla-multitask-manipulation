#!/usr/bin/env bash
# Local conversion -> complete verification -> split -> smoke -> Expert-only150k.
# Does not delete, upload, or overwrite an existing dataset/run.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo 'Usage: prepare_train_adaptive500.sh DATASET_DIRECTORY NEW_RUN_DIRECTORY [--resume-with-sampled-verification]' >&2
  exit 2
fi
dataset_path="$1"
run_path="$2"
resume_sampled=false
audit_flags=()
if [[ $# == 3 ]]; then
  [[ "$3" == --resume-with-sampled-verification ]] || exit 2
  resume_sampled=true
  audit_flags=(--allow-sampled-verification)
fi
raw_path=/mnt/sda1/lerobot_experiments/panda_adaptive_fixedhover_500ep_20261119
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export UV_NO_CACHE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_DATASETS_CACHE=/tmp/adaptive500-hf-cache OMP_NUM_THREADS=2 MUJOCO_GL=egl
export NUMBA_CACHE_DIR=/tmp/numba-five-block MPLCONFIGDIR=/tmp/mpl-five-block
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run=(uv run --no-project --python /home/eslab/miniconda3/envs/flowvla/bin/python python -u)
pipeline_dir="$PWD/var/custom_goal_pair/adaptive500_preflight_20261120"
mkdir -p "$pipeline_dir"
stage() {
  "${run[@]}" - "$pipeline_dir/pipeline_status.json" "$1" "$dataset_path" "$run_path" <<'PY'
import datetime, json, os, sys
from pathlib import Path
from zoneinfo import ZoneInfo
p=Path(sys.argv[1]); temporary=p.with_suffix('.tmp')
temporary.write_text(json.dumps(dict(state=sys.argv[2], updated=datetime.datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
                                   dataset=sys.argv[3], run=sys.argv[4], supervisor_pid=os.getppid()),indent=2))
temporary.replace(p)
PY
}
trap 'code=$?; if ((code != 0)); then stage "FAILED_exit_${code}"; fi' EXIT
stage PREFLIGHT
"${run[@]}" - "$dataset_path" "$run_path" "$resume_sampled" <<'PY'
import json, shutil, sys
from pathlib import Path
audit=json.loads(Path('var/custom_goal_pair/adaptive500_preflight_20261120/raw_audit.json').read_text())
assert audit['passed'] and audit['count']==500
resume_sampled=sys.argv[3]=='true'
for index,value in enumerate(sys.argv[1:3]):
    path=Path(value)
    if index==0 and resume_sampled:
        manifest=json.loads((path/'conversion_manifest.json').read_text())
        assert len(manifest['episodes'])==500 and manifest['fps']==20
    else:
        assert not path.exists(), f'Refusing to overwrite: {path}'
    assert path.parent.is_dir(), f'Parent must exist: {path.parent}'
data_parent, run_parent=map(lambda s: Path(s).parent,sys.argv[1:3])
estimate=83.2321296883747*(audit['train_frames']/594641)*1.2
same_disk=data_parent.stat().st_dev==run_parent.stat().st_dev
if not resume_sampled:
    assert shutil.disk_usage(data_parent).free/2**30 > estimate+(50 if same_disk else 15), 'Insufficient conversion space'
assert shutil.disk_usage(run_parent).free/2**30 > 50, 'Insufficient training/checkpoint reserve'
print({'estimated_conversion_gib_with_margin':estimate,'training_reserve_gib':50},flush=True)
PY
if [[ "$resume_sampled" == true ]]; then
  stage VERIFYING_NUMERIC_AND_VIDEO_SAMPLES
  "${run[@]}" -m lerobot.grad_project.simulation.verify_five_block_conversion "$dataset_path" --sampled-video
else
  stage CONVERTING
  "${run[@]}" -m lerobot.grad_project.simulation.convert_five_block_to_lerobot \
    --source "$raw_path" --output "$dataset_path" --repo-id local/panda_adaptive500_20fps
  stage VERIFYING_CONVERSION
  "${run[@]}" -m lerobot.grad_project.simulation.verify_five_block_conversion "$dataset_path"
fi
stage PREPARING_SPLIT
"${run[@]}" -m lerobot.grad_project.training.train_adaptive500_baseline \
  --dataset-root "$dataset_path" --output "$run_path" --prepare "${audit_flags[@]}"
stage TRAINING_SMOKE
"${run[@]}" -m lerobot.grad_project.training.train_adaptive500_baseline \
  --dataset-root "$dataset_path" --output "$run_path" --smoke "${audit_flags[@]}"
stage ROLLOUT_INTERFACE_SMOKE
"${run[@]}" - "$run_path" <<'PY'
import json, sys, torch
from pathlib import Path
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.grad_project.simulation.evaluate_five_block_baseline import evaluate
root=Path(sys.argv[1]); manifest=json.loads((root/'split.json').read_text())
complete=json.loads((root/'smoke/complete.json').read_text())
checkpoint=Path(complete['checkpoint'])
policy=SmolVLAPolicy.from_pretrained(checkpoint).float().cuda().eval()
pre,post=make_pre_post_processors(policy_cfg=policy.config,pretrained_path=checkpoint)
ids=[next(e['episode_index'] for e in manifest['episodes'] if e['split']=='validation' and e['task']==t) for t in ('slot','stack')]
evaluate(policy,pre,post,manifest,root/'rollout_smoke',max_steps=2,episode_ids=ids)
print('Both task reset images/states and rollout interface passed; not a success-rate test',flush=True)
PY
stage TRAINING_150K
"${run[@]}" -m lerobot.grad_project.training.train_adaptive500_baseline \
  --dataset-root "$dataset_path" --output "$run_path" "${audit_flags[@]}"
stage COMPLETE
