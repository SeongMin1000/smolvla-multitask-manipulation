"""Uncensored matched-layout final single/joint evaluations for descent analysis."""

import argparse
import json
import os
import random
import subprocess
from pathlib import Path

from lerobot.grad_project.simulation.evaluate_libero_prompt_pairs import fingerprint, max_streak

ROOT = Path("var/libero90_pair/long_baseline_seed20261116")
OUT = ROOT / "final_directional_comparison_20261117"
MOVING = "akita_black_bowl_2"
GOALS = {"A": "plate_1", "B": "akita_black_bowl_3"}


def run(out):
    free = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", "0"], text=True)
    if int(free.strip()) < 8192:
        raise RuntimeError("Need 8GiB free GPU memory")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("LIBERO_CONFIG_PATH", str(Path("var/libero/setup_check/config").resolve()))
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from lerobot.envs.libero import LiberoEnv, _get_suite
    from lerobot.envs.utils import preprocess_observation
    from lerobot.grad_project.training.libero_pair_data import load_manifest
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor import PolicyProcessorPipeline
    from lerobot.processor.env_processor import LiberoProcessorStep

    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=False)
    specs = [("single_A", "A_eval_010000", ("A",)),
             ("single_B", "B_eval_010000", ("B",)),
             ("joint", "joint_eval_020000", ("A", "B"))]
    checkpoints = {label: json.loads((ROOT / folder / "summary.json").read_text())["checkpoint"]
                   for label, folder, _ in specs}
    plan = {"checkpoints": checkpoints, "initial_states": list(range(10)),
            "task_ids": {"A": 14, "B": 17}, "steps": 400, "fps": 20,
            "seed_base": 20261116, "no_early_success_stop": True,
            "image_size": 128, "chunk_size": 50, "execute_steps": 10,
            "inference": "FP32 parameters, BF16 autocast; native normalized processor and gripper; clip [-1,1]",
            "training_comparison": "single10k vs joint20k, matched per-task frame exposure; one training seed; batch differs",
            "reason": "Original success-terminated rollouts censor opening; all40 conditions re-executed to20s"}
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    tasks = {t["key"]: t for t in load_manifest()["tasks"]}
    env_pre = PolicyProcessorPipeline(steps=[LiberoProcessorStep()])
    suite = _get_suite("libero_90")
    records, initial_signatures = [], {}

    def add_batch(value):
        return {k: add_batch(v) for k, v in value.items()} if isinstance(value, dict) else value[None]

    for label, folder, keys in specs:
        checkpoint = checkpoints[label]
        policy = SmolVLAPolicy.from_pretrained(checkpoint).float().to("cuda").eval()
        pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=checkpoint)
        assert policy.config.chunk_size == 50 and policy.config.n_action_steps == 10
        for key in keys:
            for init in range(10):
                seed = 20261116 + init
                random.seed(seed)
                np.random.seed(seed)
                env = LiberoEnv(suite, tasks[key]["id"], "libero_90", obs_type="pixels_agent_pos",
                                observation_width=128, observation_height=128, episode_length=400)
                try:
                    env.init_state_id = init
                    obs, _ = env.reset(seed=seed)
                    native = env._env.env
                    signature = fingerprint({"obs": obs, "sim_state": native.sim.get_state().flatten()})
                    pair_key = (key, init)
                    if label == "joint":
                        assert signature == initial_signatures[pair_key], "Single/joint initial state mismatch"
                    else:
                        initial_signatures[pair_key] = signature
                    policy.reset()
                    torch.manual_seed(seed)

                    def snapshot():
                        pos = {k: native.sim.data.body_xpos[native.obj_body_id[k]].copy()
                               for k in (MOVING, *GOALS.values(), "akita_black_bowl_1")}
                        return {"positions": {k: v.tolist() for k, v in pos.items()},
                                "on": {k: bool(native._eval_predicate(["on", MOVING, goal])) for k, goal in GOALS.items()},
                                "goal_distance_xy_mm": {k: float(np.linalg.norm((pos[MOVING]-pos[goal])[:2])*1000) for k, goal in GOALS.items()}}

                    initial = snapshot()
                    trace = []
                    stem = f"{label}_{key}_init{init:02d}"
                    with imageio.get_writer(out / f"{stem}.mp4", fps=20) as writer:
                        for step in range(400):
                            batch = env_pre(preprocess_observation(add_batch(obs)))
                            batch["task"] = [tasks[key]["language"]]
                            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                                action = post(policy.select_action(pre(batch)))[0].float().cpu().numpy()
                            assert action.shape == (7,) and np.isfinite(action).all()
                            action = np.clip(action, -1, 1)
                            raw, _, _, _ = env._env.step(action)
                            obs = env._format_raw_obs(raw)
                            row = snapshot()
                            row.update(step=step, time_s=(step+1)/20, env_action=action.tolist(),
                                       lift_mm=(row["positions"][MOVING][2]-initial["positions"][MOVING][2])*1000)
                            trace.append(row)
                            writer.append_data(np.concatenate([obs["pixels"][k][::-1, ::-1] for k in ("image", "image2")], axis=1))
                    other = "B" if key == "A" else "A"
                    old = json.loads((ROOT / folder / f"{key}_init{init:02d}.json").read_text())
                    old_actions = np.array([r["action"] for r in old])
                    new_prefix = np.array([r["env_action"] for r in trace[:len(old)]])
                    record = {"model": label, "prompt": key, "init": init, "seed": seed,
                              "checkpoint": checkpoint, "steps": len(trace), "video": f"{stem}.mp4",
                              "initial_fingerprint": signature,
                              "correct_ever": any(r["on"][key] for r in trace),
                              "correct_final": trace[-1]["on"][key],
                              "other_ever": any(r["on"][other] for r in trace),
                              "lifted_20mm_for_10_steps": max_streak(r["lift_mm"]>=20 for r in trace)>=10,
                              "first_correct_step": next((r["step"] for r in trace if r["on"][key]), None),
                              "original_prefix_max_action_difference": float(np.max(np.abs(old_actions-new_prefix))),
                              "original_success_trace_mismatch_count": sum(bool(old[i]["success"])!=trace[i]["on"][key] for i in range(len(old))),
                              "final_goal_distance_xy_mm": trace[-1]["goal_distance_xy_mm"]}
                    (out / f"{stem}.json").write_text(json.dumps({"initial": initial, "trajectory": trace, "record": record}))
                    records.append(record)
                    (out / "episodes.json").write_text(json.dumps(records, indent=2))
                    print(json.dumps({k:v for k,v in record.items() if k not in ("initial_fingerprint","checkpoint")}), flush=True)
                finally:
                    env.close()
        del policy, pre, post
        torch.cuda.empty_cache()
    (out / "complete.txt").write_text("complete\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    run(parser.parse_args().output)
