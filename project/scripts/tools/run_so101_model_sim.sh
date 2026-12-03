#!/usr/bin/env bash
# Native checkpoint + its own processors; fresh camera/layout snapshot; no hardware.
set -euo pipefail
SIM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
SIM_PYTHON="${SIM_PYTHON:-${HOME}/miniconda3/envs/flowvla/bin/python}"
SIM_MODEL="${SIM_MODEL:-${SIM_ROOT}/outputs/train/smolvla_multitask_5blocks_v3_575ep_fullft_b16_300k/checkpoints/285000/pretrained_model}"
SIM_PROCESSOR="${SIM_PROCESSOR:-${SIM_MODEL}}"
SIM_SECONDS="${SIM_SECONDS:-30}"
SIM_TASK="${SIM_TASK:-2}"
SIM_REFRESH="${SIM_REFRESH:-35}"
SIM_OUTPUT_DIR="${SIM_OUTPUT_DIR:-${SIM_ROOT}/var/sim/model_$(date +%Y%m%d_%H%M%S)_$$}"
SIM_PREPARE_ONLY="${SIM_PREPARE_ONLY:-0}"
export PYTHONPATH="${SIM_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export UV_NO_CACHE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
cd "${SIM_ROOT}"
uv run --no-project --python "${SIM_PYTHON}" python - \
  "${SIM_MODEL}" "${SIM_PROCESSOR}" "${SIM_SECONDS}" "${SIM_TASK}" \
  "${SIM_REFRESH}" "${SIM_OUTPUT_DIR}" "${SIM_PREPARE_ONLY}" <<'PY'
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

from lerobot.grad_project.simulation.scene import build

model, processor = [Path(p).expanduser().resolve() for p in sys.argv[1:3]]
seconds, task, refresh = float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
out = Path(sys.argv[6]).expanduser().resolve()
prepare_only = sys.argv[7] == "1"
if not math.isfinite(seconds) or not 0 < seconds <= 30 or task not in (1, 2) or not 1 <= refresh <= 50:
    raise ValueError("SIM_SECONDS:0..30; SIM_TASK:1/2; SIM_REFRESH:1..50")
for path in [model / "model.safetensors", model / "config.json",
             processor / "policy_preprocessor.json", processor / "policy_postprocessor.json"]:
    if not path.is_file():
        raise FileNotFoundError(path)
for filename in ["policy_preprocessor.json", "policy_postprocessor.json"]:
    for step in json.loads((processor / filename).read_text())["steps"]:
        if "state_file" in step and not (processor / step["state_file"]).is_file():
            raise FileNotFoundError(processor / step["state_file"])
if not prepare_only:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable in this terminal. Check nvidia-smi and run in the GPU-enabled desktop environment. No inference was started.")
config_path = Path("project/config/simulation/so101_dataset_v1.json")
config_bytes = config_path.read_bytes()
config = json.loads(config_bytes)
out.mkdir(parents=True, exist_ok=False)
scene = build(config, out / "scene")
recipe = {
    "parent": str(model), "processor": str(processor),
    "prompts": [
        "Pick up the 5 blocks in sequence (red, yellow, wood, green, blue), then place each block separately into its designated target position.",
        "Pick up the 5 blocks in sequence (red, yellow, wood, green, blue), then hover over the target area and stack each block on top of the previous block.",
    ],
    "processor_selection": "Checkpoint-native by default; SIM_PROCESSOR override is explicit",
}
recipe_path = out / "inference_recipe.json"
recipe_path.write_text(json.dumps(recipe, indent=2) + "\n")
command = [sys.executable, "-m", "lerobot.grad_project.simulation.rollout",
           "--scene", str(scene), "--config", str(out / "scene/config.json"),
           "--recipe", str(recipe_path), "--output-dir", str(out / "rollout"),
           "--seconds", str(seconds), "--refresh", str(refresh), "--task", str(task)]
manifest = {"model": str(model), "processor": str(processor), "task": task,
            "prompt": recipe["prompts"][task - 1], "seconds": seconds, "refresh": refresh,
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "scene_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(),
            "command": command, "prepare_only": prepare_only,
            "initialization": "observe; five free blocks on table; no held-object initialization",
            "control": "synchronous native50-command chunks; no historical network latency/mixing emulation"}
(out / "launch.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({k: v for k, v in manifest.items() if k != "command"}, indent=2), flush=True)
if prepare_only:
    print(f"PREPARED ONLY; model was not loaded and inference was not run.\n{out}")
else:
    subprocess.run(command, check=True)
    print(f"VIDEO: {out / 'rollout/rollout.mp4'}\nTRACE: {out / 'rollout/trace.json'}", flush=True)
PY
