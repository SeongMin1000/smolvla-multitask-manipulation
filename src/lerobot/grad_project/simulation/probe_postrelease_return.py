"""Compare expert and policy post-release inputs at a fixed checkpoint.

Diagnostic only: raw expert images, common flow noise, and 50-action physical
continuations. No policy, dataset, or production evaluation settings are edited.
"""

import argparse
import json
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image

from lerobot.grad_project.simulation.collect_custom_goal_pair import state_vector
from lerobot.grad_project.simulation.five_block_goal_pair import make_env
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

CAMERAS = ("agentview", "robot0_eye_in_hand")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.root / "split.json").read_text())
    checkpoint = args.root / "train/checkpoints/125000/pretrained_model"
    torch.set_num_threads(2)
    policy = SmolVLAPolicy.from_pretrained(str(checkpoint)).float().cuda().eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(checkpoint))
    seeds = [20261121, 20261122, 20261123]
    reports, executions = [], []

    def predict(state, images, prompt, home, label, episode, reference=None):
        Image.fromarray(np.concatenate(images, axis=1)).save(args.output / f"{episode}_{label}.png")
        batch = {"observation.state": torch.from_numpy(state.copy())[None], "task": [prompt]}
        batch.update({f"observation.images.camera{i}": torch.from_numpy(im.copy()).permute(2, 0, 1)[None].float() / 255
                      for i, im in enumerate(images, 1)})
        direction = home - state[:3]
        direction /= np.linalg.norm(direction)
        first_actions = None
        for seed in seeds:
            torch.manual_seed(seed)
            noise = policy.model.sample_noise((1, 50, policy.config.max_action_dim), "cuda")
            policy.reset()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                actions = post(policy.predict_action_chunk(pre(batch), noise=noise))[0].float().cpu().numpy()
            if first_actions is None:
                first_actions = actions.copy()
            clipped = np.clip(actions, -1, 1)
            row = dict(episode=episode, label=label, seed=seed, state=state.tolist(),
                       home_distance_mm=float(np.linalg.norm(home-state[:3])*1000),
                       mean_z_command=float(clipped[:, 2].mean()),
                       mean_home_direction_command=float((clipped[:, :3] @ direction).mean()),
                       close_fraction=float((clipped[:, -1] > 0).mean()),
                       mean_gripper_command=float(clipped[:, -1].mean()), actions=actions.tolist())
            if reference is not None:
                row.update(reference_mean_z_command=float(reference[:, 2].mean()),
                           reference_mean_home_direction_command=float((reference[:, :3] @ direction).mean()),
                           reference_mean_gripper_command=float(reference[:, -1].mean()),
                           action_mae=float(np.abs(actions-reference).mean()))
            reports.append(row)
            (args.output / "predictions.json").write_text(json.dumps(reports, indent=2))
            print(json.dumps({k: v for k, v in row.items() if k not in ("actions", "state")}), flush=True)
        return first_actions

    for folder, ei in [("rollout_train_125000", 180), ("rollout_train_125000", 390), ("rollout_125000", 50)]:
        entry = next(e for e in manifest["episodes"] if e["episode_index"] == ei)
        with h5py.File(Path(manifest["raw_source"]) / entry["source_file"]) as f:
            record = json.loads(f.attrs["record"])
            home = np.array(next(x["xyz"] for x in record["events"] if x["event"] == "observe_pose"))
            phase, color = f["phase"][:], f["color"][:]
            start = int(np.flatnonzero((phase == b"return_observe") & (color == b"red"))[0])
            retreat = int(np.flatnonzero((phase == b"retreat") & (color == b"red"))[0])
            expert_actions = f["action"][:]
            expert_anchor = None
            for label, frame in [("expert_release_end", retreat), ("expert_return_start", start), ("expert_return_middle", start+20)]:
                state = f["state"][frame]
                images = [f[f"obs/{c}_image"][frame] for c in CAMERAS]
                actions = predict(state, images, entry["prompt"], home, label, ei, expert_actions[frame:frame+50])
                if frame == start:
                    expert_anchor = (state, images, actions)

        old = json.loads((args.root / "train" / folder / f"trace_{ei:03d}.json").read_text())
        paired_chunks = json.loads((args.paired / f"{ei}_n50_chunks.json").read_text())
        paired_trace = json.loads((args.paired / f"{ei}_n50_trace.json").read_text())
        for source in ("expert", "rollout"):
            env = make_env(entry["task"], record["seed"], 512, True,
                           args.root / "train" / folder / f"config_{ei:03d}.json")
            try:
                env.set_episode_plan(record["episode_plan"])
                obs = env.reset()
                for cam in CAMERAS:
                    env._observables[cam+"_image"].set_enabled(False)
                replay = (expert_actions[:start] if source == "expert" else
                          np.concatenate([np.array([r["action"] for r in old[:600]], dtype=np.float32),
                                          np.array(paired_chunks[0]["actions"], dtype=np.float32)]))
                for action in replay:
                    obs, *_ = env.step(np.clip(action, -1, 1))
                state = state_vector(obs)
                images = [env.sim.render(width=512, height=512, camera_name=c)[::-1].copy() for c in CAMERAS]
                if source == "expert":
                    expected_state, expected_images, actions = expert_anchor
                    state_error = float(np.max(np.abs(state-expected_state)))
                    image_error = max(float(np.abs(im.astype(float)-ref.astype(float)).mean()) for im, ref in zip(images, expected_images))
                    assert state_error < 1e-5, (ei, state_error)
                    assert image_error < 0.01, (ei, image_error)
                else:
                    expected = paired_trace[49]
                    state_error = float(np.max(np.abs(state[:3]-expected["eef_xyz"])))
                    assert state_error < 1e-5, (ei, state_error)
                    assert max(np.linalg.norm(np.array(env.geometry()["positions"][c])-expected["geometry"]["positions"][c]) for c in env.order) < 1e-5
                    image_error = None
                    actions = predict(state, images, entry["prompt"], home, "rollout_after50", ei)
                initial = state.copy()
                rows = []
                video = f"{ei}_{source}_continuation50.mp4"
                with imageio.get_writer(args.output / video, fps=20, codec="libx264", quality=7) as writer:
                    for action in actions:
                        writer.append_data(np.concatenate([env.sim.render(width=512, height=512, camera_name=c)[::-1].copy() for c in CAMERAS], axis=1))
                        obs, *_ = env.step(np.clip(action, -1, 1))
                        rows.append(dict(state=state_vector(obs).tolist(), geometry=env.geometry()))
                final = state_vector(obs)
                summary = dict(episode=ei, task=entry["task"], split=entry["split"], source=source,
                               seed=seeds[0], frames=50, video=video, replay_state_max_abs_error=state_error,
                               replay_image_mae=image_error, initial_state=initial.tolist(), final_state=final.tolist(),
                               actual_z_change_mm=float((final[2]-initial[2])*1000),
                               actual_home_distance_reduction_mm=float((np.linalg.norm(initial[:3]-home)-np.linalg.norm(final[:3]-home))*1000),
                               final_home_distance_mm=float(np.linalg.norm(final[:3]-home)*1000))
                executions.append(summary)
                (args.output / f"{ei}_{source}_execution.json").write_text(json.dumps(rows))
                (args.output / "executions.json").write_text(json.dumps(executions, indent=2))
                print("EXECUTION " + json.dumps(summary), flush=True)
            finally:
                env.close()
    (args.output / "complete.json").write_text(json.dumps(dict(checkpoint=str(checkpoint), episodes=3,
        predictions=len(reports), executions=len(executions), seeds=seeds, full_task_success_evaluated=False,
        limitation="Expert and rollout states differ; comparison diagnoses sensitivity, not which feature causes it. Command projections are not physical displacement."), indent=2))


if __name__ == "__main__":
    main()
