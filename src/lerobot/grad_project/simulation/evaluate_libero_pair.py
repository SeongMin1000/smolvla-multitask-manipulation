"""Closed-loop evaluation of saved pair checkpoints, using official success predicates."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.abspath("var/libero/setup_check/config"))
os.environ.setdefault("MUJOCO_GL", "egl")


def main():
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from lerobot.envs.libero import LiberoEnv, _get_suite
    from lerobot.envs.utils import preprocess_observation
    from lerobot.grad_project.training.libero_pair_data import ROOT, load_manifest
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor import PolicyProcessorPipeline
    from lerobot.processor.env_processor import LiberoProcessorStep

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tasks", choices=["A", "B", "both"], default="both")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--init-start", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=400)
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    policy = SmolVLAPolicy.from_pretrained(args.checkpoint).float().to("cuda").eval()
    pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=args.checkpoint)
    env_pre = PolicyProcessorPipeline(steps=[LiberoProcessorStep()])
    suite = _get_suite("libero_90")
    records = []

    def add_batch(value):
        return {k: add_batch(v) for k, v in value.items()} if isinstance(value, dict) else value[None]

    for task in load_manifest()["tasks"]:
        if args.tasks != "both" and task["key"] != args.tasks:
            continue
        env = LiberoEnv(suite, task["id"], "libero_90", obs_type="pixels_agent_pos",
                        observation_width=128, observation_height=128, episode_length=args.max_steps)
        try:
            for init in range(args.init_start, args.init_start + args.episodes):
                env.init_state_id = init
                obs, _ = env.reset(seed=20261116 + init)
                policy.reset()
                torch.manual_seed(20261116 + init)
                frames = []
                trace = []
                wrong_target = "akita_black_bowl_3" if task["key"] == "A" else "plate_1"
                success = False
                wrong_any = False
                clipped_components = 0
                for step in range(args.max_steps):
                    batch = env_pre(preprocess_observation(add_batch(obs)))
                    batch["task"] = [task["language"]]
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        predicted = policy.select_action(pre(batch))
                        action = post(predicted)[0].float().cpu().numpy()
                    assert action.shape == (7,) and np.isfinite(action).all()
                    clipped_components += int((np.abs(action) > 1).sum())
                    action = np.clip(action, -1, 1)
                    obs, _, terminated, truncated, info = env.step(action)
                    success = bool(info["is_success"])
                    wrong = bool(env._env.env._eval_predicate(["on", "akita_black_bowl_2", wrong_target]))
                    wrong_any |= wrong
                    trace.append({"step": step, "action": action.tolist(), "success": success, "wrong_goal": wrong})
                    frames.append(np.concatenate([v[::-1, ::-1] for v in obs["pixels"].values()], axis=1))
                    if terminated or truncated:
                        break
                video = f'{task["key"]}_init{init:02d}.mp4'
                imageio.mimsave(out / video, frames, fps=20)
                (out / video.replace(".mp4", ".json")).write_text(json.dumps(trace))
                record = {"task": task["key"], "language": task["language"], "init_state": init,
                          "success": success, "wrong_goal_any": wrong_any, "steps": len(trace),
                          "clipped_action_components": clipped_components, "video": video}
                records.append(record)
                (out / "episodes.json").write_text(json.dumps(records, indent=2))
                print(json.dumps(record), flush=True)
        finally:
            env.close()
    summary = {"checkpoint": str(args.checkpoint.resolve()), "episodes": records,
               "criterion": "official LIBERO first-success termination", "chunk_size": policy.config.chunk_size,
               "actions_before_replan": policy.config.n_action_steps,
               "initial_states": "official fixed states; same indices and inference seeds for model comparisons",
               "training_seed_replications": 1}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    page = '<!doctype html><meta charset="utf-8"><title>LIBERO model rollout</title><style>body{background:#182027;color:#eee;font-family:sans-serif;margin:30px}video{max-width:100%}</style><h1>학습 모델의 실제 closed-loop 실행</h1>'
    for r in records:
        page += f'<h2>{r["task"]} / init {r["init_state"]} / success {r["success"]}</h2><video controls width="768" src="{r["video"]}"></video>'
    (out / "index.html").write_text(page)


if __name__ == "__main__":
    main()
