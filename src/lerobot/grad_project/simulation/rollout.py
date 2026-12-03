"""Bounded native SmolVLA closed-loop simulation; observations always come from physics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def closed_loop(env, predictor, task, steps, refresh):
    """Consume a prefix, observe the resulting state, replace with a fresh chunk.

    Deterministic synchronous refresh, no emulation of historical network latency
    or weighted asynchronous queue mixing. No GT/reset/attachment inside the loop.
    """
    if not 1 <= refresh <= 50 or not 1 <= steps <= 900:
        raise ValueError("Bounded to900physics steps and1..50refresh commands")
    chunk = None
    for step in range(steps):
        renewed = step % refresh == 0
        if renewed:
            chunk = np.asarray(predictor(env.observation(task)), dtype=np.float64)
            if chunk.shape != (50, 6) or not np.isfinite(chunk).all():
                raise ValueError("Native predictor must return50finite six-dimensional commands")
        command = chunk[step % refresh].copy()
        before = env.state().copy()
        after = env.step(command)
        yield {
            "step": step,
            "renewed": renewed,
            "before": before.tolist(),
            "command": command.tolist(),
            "after": after.tolist(),
            "blocks": {k: v.tolist() for k, v in env.block_positions().items()},
        }


def main():
    import cv2
    import torch

    from lerobot.grad_project.paths import lerobot_root
    from lerobot.grad_project.simulation.environment import SO101Environment
    from lerobot.grad_project.simulation.live_policy import NativePredictor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--recipe", type=Path, required=True, help="Existing matched native model/processor recipe"
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=2.4)
    parser.add_argument("--refresh", type=int, default=35)
    parser.add_argument("--task", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if not 0 < args.seconds <= 30:
        parser.error("Simulation bounded to30seconds per invocation")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    plan = json.loads(args.recipe.read_text())
    if args.checkpoint is not None:
        plan["parent"] = str(args.checkpoint.resolve())
    cfg = json.loads(args.config.read_text())
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    torch.set_num_threads(4)
    predict = NativePredictor(plan)

    env = SO101Environment(args.scene, cfg)
    video = cv2.VideoWriter(str(out / "rollout.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 480))
    if not video.isOpened():
        raise RuntimeError("Video encoder unavailable")
    rows = []
    try:
        for row in closed_loop(
            env, predict, plan["prompts"][args.task - 1], round(args.seconds * 30), args.refresh
        ):
            rows.append(row)
            video.write(np.concatenate([env.image("top"), env.image("wrist")], axis=1)[..., ::-1])
        result = {
            "steps": len(rows),
            "physics_seconds": env.data.time,
            "prediction_calls": predict.calls,
            "refresh": args.refresh,
            "policy": plan["parent"],
            "processor": plan["processor"],
            "task": plan["prompts"][args.task - 1],
            "scene_status": cfg["status"],
            "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
            "scene_sha256": hashlib.sha256(args.scene.read_bytes()).hexdigest(),
            "torch_version": torch.__version__,
            "GT_observations_in_loop": False,
            "GT_resets_after_initialization": 0,
            "automatic_block_attachment": False,
            "native_chunk": 50,
            "native_denoising_steps": predict.policy.config.num_steps,
            "asynchronous_latency_or_weighted_mixing_emulated": False,
            "root": str(lerobot_root()),
            "interpretation": "Integration smoke only; draft geometry/physics and no real-world efficacy claim",
        }
        (out / "trace.json").write_text(json.dumps(rows, indent=2) + "\n")
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "prediction_calls"}, indent=2))
    finally:
        video.release()
        env.close()


if __name__ == "__main__":
    main()
