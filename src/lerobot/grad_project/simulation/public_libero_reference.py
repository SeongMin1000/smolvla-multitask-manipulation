"""Prepare/evaluate the pinned alexsuw LIBERO-90 reference without retraining.

The public NVIDIA conversion uses a 0=closed, 1=open gripper channel, unlike
our native-HDF5 baselines. Its suite statistics and camera keys are mandatory.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path("var/libero90_pair/public_reference/alexsuw_seen100k")
MODEL_ID = "alexsuw/smolvla-libero-fewshot-seen-expert-100k"
REVISION = "96b6cfc66acf1c40c1d243961f88bbf13eb9efa9"
WEIGHTS_SHA = "2cd510a594a87580f7368b782ca9b37332c0e5002d807093c759e95fbfb57c88"
STATS_SHA = "c94365b890de21d4201d0ae15cdc3811b7cbe0ed9a243f078a022aa43f2f5076"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def dataset_action_to_env(action):
    import numpy as np

    result = np.asarray(action, dtype=np.float32).copy()
    if result.shape != (7,) or not np.isfinite(result).all():
        raise ValueError("Expected a finite, unnormalized seven-dimensional action")
    # Upstream clips only the gripper; controller handles the six OSC channels.
    result[6] = 1.0 if np.clip(result[6], 0, 1) < 0.5 else -1.0
    return result


def load_reference(root, device):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

    if digest(root / "weights.pt") != WEIGHTS_SHA:
        raise ValueError("Public checkpoint checksum mismatch")
    if digest(root / "normalization_stats.json") != STATS_SHA:
        raise ValueError("Pinned LIBERO-90 normalization checksum mismatch")
    # Construct locally, then require EVERY trained parameter to load. No base
    # weight download, fallback random parameters, or unsafe pickle loading.
    config_dir = root / "runtime_config"
    config_dir.mkdir(exist_ok=True)
    raw = json.loads((root / "base_config.json").read_text())
    raw.update(device="cpu", load_vlm_weights=False, push_to_hub=False, n_action_steps=10)
    (config_dir / "config.json").write_text(json.dumps(raw, indent=2))
    config = PreTrainedConfig.from_pretrained(config_dir)
    config.input_features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
        "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
        "observation.images.wrist_image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
    }
    config.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    policy = SmolVLAPolicy(config)
    # Match upstream from_pretrained: BF16 VLM, FP32 expert and projections.
    policy.model.vlm_with_expert.vlm.to(dtype=torch.bfloat16)
    weights = torch.load(root / "weights.pt", map_location="cpu", weights_only=True, mmap=True)
    policy.load_state_dict(weights, strict=True)
    policy.to(device).eval()
    policy.config.device = device
    stats = json.loads((root / "normalization_stats.json").read_text())
    pre, post = make_smolvla_pre_post_processors(policy.config, stats)
    policy.reset()
    return policy, pre, post, stats


def prepare(root):
    import numpy as np
    import torch

    torch.set_num_threads(2)
    policy, pre, post, stats = load_reference(root, "cpu")
    batch = {
        "observation.state": torch.tensor([stats["observation.state"]["mean"]], dtype=torch.float32),
        "observation.images.image": torch.zeros(1, 3, 256, 256),
        "observation.images.wrist_image": torch.zeros(1, 3, 256, 256),
        "task": ["put the middle black bowl on the plate"],
    }
    processed = pre(batch)
    assert torch.allclose(processed["observation.state"], torch.zeros(1, 8), atol=1e-6)
    restored = post(torch.zeros(1, 7)).cpu().numpy()[0]
    np.testing.assert_allclose(restored, stats["action"]["mean"], atol=1e-6)
    assert dataset_action_to_env([0] * 6 + [0])[6] == 1
    assert dataset_action_to_env([0] * 6 + [1])[6] == -1
    assert not torch.cuda.is_initialized()
    report = {
        "model": MODEL_ID, "revision": REVISION,
        "weights_sha256": digest(root / "weights.pt"),
        "normalization_sha256": digest(root / "normalization_stats.json"),
        "strict_cpu_load": True, "pre_post_roundtrip": True,
        "gripper_mapping": "dataset [0 closed,1 open] -> env [+1 close,-1 open], threshold 0.5",
        "image_size": 256, "raw_image_transform": "LiberoProcessorStep rot180 exactly once",
        "state_dim": 8, "action_dim": 7, "chunk_size": policy.config.chunk_size,
        "execute_steps": policy.config.n_action_steps, "flow_steps": policy.config.num_steps,
        "gpu_used": False, "policy_forward_tested": False, "rollout_tested": False,
        "comparison_role": "90-task public reference, not controlled A-only/B-only baseline",
    }
    (root / "prepared.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def run(args):
    import random
    import subprocess

    # Do not race the active A/B/joint queue during its checkpoint/eval gaps.
    queue = Path("var/libero90_pair/long_baseline_seed20261116")
    if (queue / "queue.pid").exists():
        pid = int((queue / "queue.pid").read_text().strip())
        proc = Path(f"/proc/{pid}/cmdline")
        if proc.exists() and b"train_libero90_long_baselines" in proc.read_bytes():
            raise RuntimeError("Long baseline queue is active; run reference after it exits.")
    free = subprocess.check_output([
        "nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", "0"
    ], text=True)
    if int(free.strip()) < 8192:
        raise RuntimeError("Need at least 8 GiB free VRAM for this unprofiled reference rollout.")
    if not (args.root / "prepared.json").exists():
        raise RuntimeError("Run prepare first")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("LIBERO_CONFIG_PATH", str(Path("var/libero/setup_check/config").resolve()))
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from lerobot.envs.libero import LiberoEnv, _get_suite
    from lerobot.envs.utils import preprocess_observation
    from lerobot.grad_project.training.libero_pair_data import load_manifest
    from lerobot.processor import PolicyProcessorPipeline
    from lerobot.processor.env_processor import LiberoProcessorStep

    torch.set_num_threads(2)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    policy, pre, post, _ = load_reference(args.root, "cuda")
    env_pre = PolicyProcessorPipeline(steps=[LiberoProcessorStep()])
    suite = _get_suite("libero_90")
    records = []

    def add_batch(value):
        return {k: add_batch(v) for k, v in value.items()} if isinstance(value, dict) else value[None]

    for task in load_manifest()["tasks"]:
        if args.tasks != "both" and task["key"] != args.tasks:
            continue
        for init in range(args.init_start, args.init_start + args.episodes):
            seed = 20261116 + init
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            # Fresh env each episode: reset must recreate physical scene.
            env = LiberoEnv(suite, task["id"], "libero_90", obs_type="pixels_agent_pos",
                            observation_width=256, observation_height=256, episode_length=args.max_steps)
            try:
                env.init_state_id = init
                obs, _ = env.reset(seed=seed)
                policy.reset()
                frames, trace = [], []
                for step in range(args.max_steps):
                    batch = env_pre(preprocess_observation(add_batch(obs)))
                    batch["observation.images.wrist_image"] = batch.pop("observation.images.image2")
                    batch["task"] = [task["language"]]
                    # Upstream eval uses mixed parameter dtypes without autocast.
                    with torch.inference_mode():
                        action = post(policy.select_action(pre(batch)))[0].float().cpu().numpy()
                    env_action = dataset_action_to_env(action)
                    obs, _, terminated, truncated, info = env.step(env_action)
                    success = bool(info["is_success"])
                    trace.append({"step": step, "dataset_action": action.tolist(),
                                  "env_action": env_action.tolist(), "success": success})
                    frames.append(np.concatenate([obs["pixels"][key][::-1, ::-1]
                                                  for key in ("image", "image2")], axis=1))
                    if success or terminated or truncated:
                        break
                name = f'{task["key"]}_init{init:02d}'
                imageio.mimsave(out / f"{name}.mp4", frames, fps=20)
                (out / f"{name}.json").write_text(json.dumps(trace))
                record = {"task": task["key"], "language": task["language"], "init_state": init,
                          "seed": seed, "success": success, "steps": len(trace), "video": f"{name}.mp4"}
                records.append(record)
                (out / "episodes.json").write_text(json.dumps(records, indent=2))
                print(json.dumps(record), flush=True)
            finally:
                env.close()
    summary = json.loads((args.root / "prepared.json").read_text())
    summary.update(rollout_tested=True, policy_forward_tested=True, gpu_used=True,
                   episodes=records, max_steps=args.max_steps,
                   criterion="official first success; fixed initial states; public reference protocol")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    page = '<!doctype html><meta charset="utf-8"><title>LIBERO public reference</title><h1>공개 SmolVLA A/B 평가</h1>'
    for r in records:
        page += f'<h2>{r["task"]} / init {r["init_state"]} / success {r["success"]}</h2><video controls width="768" src="{r["video"]}"></video>'
    (out / "index.html").write_text(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "pair_eval")
    parser.add_argument("--tasks", choices=["A", "B", "both"], default="both")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--init-start", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=300)
    args = parser.parse_args()
    if args.episodes < 1 or not 0 <= args.init_start < 50 or args.init_start + args.episodes > 50:
        parser.error("Use a nonempty subset of official initial states 0..49")
    if args.max_steps < 1:
        parser.error("max-steps must be positive")
    if args.mode == "prepare":
        prepare(args.root)
    else:
        run(args)


if __name__ == "__main__":
    main()
