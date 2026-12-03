#!/usr/bin/env python3
"""Offline, teacher-forced action generation and transport-data audit.

Slot-direction scores are projections in five-joint angle space, not Cartesian
positions or robot success rates. All reference poses come from saved data or
the historical runtime configuration, rather than today's target settings.
"""

import argparse
import csv
import gc
import json
import logging
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_smolvla_gradient_conflict import (
    TASK1_EPISODE_RANGES,
    TASK2_EPISODE_RANGES,
    load_model_exact_stats,
    prepare_torch_batch,
    resolve_local_path,
)
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

COLORS = ["Red", "Yellow", "Wood", "Green", "Blue"]
JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos"]


def table(root):
    return pd.concat([pd.read_parquet(f) for f in sorted((root / "data").rglob("*.parquet"))], ignore_index=True)


def quality(data):
    action = np.stack(data.action)
    state = np.stack(data["observation.state"])
    bad_frames = bad_times = bad_tasks = 0
    jumps = []
    for _, part in data.groupby("episode_index"):
        part = part.sort_values("frame_index")
        bad_frames += int(not np.array_equal(part.frame_index.to_numpy(), np.arange(len(part))))
        bad_times += int(not np.allclose(np.diff(part.timestamp), 1 / 30, atol=1e-4))
        bad_tasks += int(part.task_index.nunique() != 1)
        jumps.extend(np.linalg.norm(np.diff(np.stack(part.action)[:, :5], axis=0), axis=1))
    return dict(episodes=int(data.episode_index.nunique()), frames=len(data),
                nonfinite_action=int((~np.isfinite(action)).sum()),
                nonfinite_state=int((~np.isfinite(state)).sum()),
                noncontiguous_frame_episodes=bad_frames, bad_timestamp_episodes=bad_times,
                multiple_task_index_episodes=bad_tasks,
                arm_action_state_rmse_deg=float(np.sqrt(np.mean((action[:, :5]-state[:, :5])**2))),
                arm_step_norm_p99_deg=float(np.quantile(jumps, .99)),
                arm_step_norm_max_deg=float(np.max(jumps)))


def release_frame(action, start, stop, observe):
    for frame in range(start, stop-2):
        if (action[frame:frame+3, 5] >= 35).all() and np.sqrt(np.mean((action[frame, :5]-observe)**2)) > 10:
            return frame
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, help="LABEL=checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--clean-episodes", type=int, default=20)
    parser.add_argument("--branch-episodes-per-color", type=int, default=10)
    parser.add_argument("--noise-repeats", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    models = [value.split("=", 1) for value in args.model]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    logger = logging.getLogger("transport")
    torch.set_num_threads(8)
    clean_root = Path("eslab1234/smolvla_rwfm_general_masked575_topgrasp_755ep_v1")
    branch1_id = "eslab1234/smolvla_task1_hil_575_285k_v4_120ep_trimmed_merged"
    branch2_id = "eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged"
    b1_root, b2_root = resolve_local_path(branch1_id), resolve_local_path(branch2_id)
    raw_clean = table(clean_root)
    raw_clean = raw_clean[raw_clean.episode_index < 575]
    b1, b2 = table(b1_root), table(b2_root)
    masks = json.loads((clean_root / "meta/rwfm_learn_segments.json").read_text())["episodes"]
    historical = json.loads(subprocess.check_output(["git", "show", "71c125aa3:project/config/runtime.json"]))
    old_hover = np.array([historical["poses"]["stack_hover"][k] for k in JOINTS])
    observe = np.array([historical["poses"]["observe"][k] for k in JOINTS])
    new_hover = old_hover.copy()
    new_hover[0] = 1.0
    clean_parts = {int(ep): part.sort_values("frame_index") for ep, part in raw_clean.groupby("episode_index")}
    branch_parts = {int(ep): part.sort_values("frame_index") for ep, part in b2.groupby("episode_index")}
    clean_slots, branch_slots = {c: [] for c in COLORS}, {c: [] for c in COLORS}
    segments = []
    for ep, part in clean_parts.items():
        action = np.stack(part.action)
        for cycle in masks[str(ep)]["cycles"]:
            color = COLORS[cycle["cycle_index"]-1]
            start, stop = cycle["mask_start_frame"], cycle["mask_end_frame"]
            release = release_frame(action, start, stop, observe)
            if ep < 353:
                if release is not None:
                    clean_slots[color].append(action[release, :5])
                continue
            end = release if release is not None else stop
            distances = np.sqrt(np.mean((action[start:end, :5]-old_hover)**2, axis=1))
            hover = start + int(np.argmin(distances))
            segments.append(dict(source="clean", episode=ep, color=color, start=start, hover=hover,
                                 hover_min_deg=float(distances.min()), hover_reference="historical",
                                 release=release))
    for color, (lo, hi) in TASK1_EPISODE_RANGES.items():
        for ep in range(lo, hi+1):
            part = b1[b1.episode_index == ep].sort_values("frame_index")
            action = np.stack(part.action)
            closed = np.flatnonzero(action[:, 5] <= 12)
            if len(closed):
                release = release_frame(action, int(closed[0])+20, len(action), observe)
                if release is not None:
                    branch_slots[color].append(action[release, :5])
    intervention = json.loads((b2_root / "meta/episode_interventions.json").read_text())
    for color, (lo, hi) in TASK2_EPISODE_RANGES.items():
        for ep in range(lo, hi+1):
            action = np.stack(branch_parts[ep].action)
            distances = [np.sqrt(np.mean((action[5:, :5]-pose)**2, axis=1)) for pose in [old_hover, new_hover]]
            which = int(np.argmin([d.min() for d in distances]))
            hover = 5 + int(np.argmin(distances[which]))
            segments.append(dict(source="branch", episode=ep, color=color, start=5, hover=hover,
                                 hover_min_deg=float(distances[which].min()),
                                 hover_reference=["historical", "updated"][which],
                                 collection_source=intervention.get(str(ep), {}).get("source_dataset", "unknown")))
    references = {}
    for source, slots in [("clean", clean_slots), ("branch", branch_slots)]:
        references[source] = {}
        for color in COLORS:
            values = np.array(slots[color])
            if len(values) == 0:
                values = np.array(clean_slots[color])
            references[source][color] = dict(pose=np.median(values, axis=0).tolist(), count=len(slots[color]),
                                            pan_iqr_deg=float(np.quantile(values[:, 0], .75)-np.quantile(values[:, 0], .25)))
    audit = dict(clean=quality(raw_clean), branch_task1=quality(b1), branch_task2=quality(b2),
                 old_hover=old_hover.tolist(), updated_hover=new_hover.tolist(), slot_references=references)
    (args.output_dir / "data_audit.json").write_text(json.dumps(audit, indent=2))
    pd.DataFrame(segments).to_csv(args.output_dir / "recorded_hover_audit.csv", index=False)
    rng = np.random.default_rng(args.seed)
    selected_clean = set(int(v) for v in rng.choice(np.arange(353, 575), args.clean_episodes, replace=False))
    selected_branch = {}
    for color, (lo, hi) in TASK2_EPISODE_RANGES.items():
        selected_branch[color] = set(int(v) for v in rng.choice(np.arange(lo, hi+1), args.branch_episodes_per_color, replace=False))
    plan = []
    for segment in segments:
        source, ep, color = segment["source"], segment["episode"], segment["color"]
        if source == "clean" and ep not in selected_clean:
            continue
        if source == "branch" and ep not in selected_branch[color]:
            continue
        if segment["hover"]-segment["start"] < 10:
            continue
        parts = clean_parts if source == "clean" else branch_parts
        action = np.stack(parts[ep].action)
        target_hover = old_hover if segment["hover_reference"] == "historical" else new_hover
        slot = np.array(references[source][color]["pose"])
        axis = slot-target_hover
        axis /= np.linalg.norm(axis)
        for anchor, fraction in [("early_transport", .25), ("late_transport", .60)]:
            frame = segment["start"] + int(fraction*(segment["hover"]-segment["start"]))
            horizon = min(50, segment["hover"]-frame+1)
            for repeat in range(args.noise_repeats):
                plan.append(dict(source=source, episode=ep, color=color, anchor=anchor, frame=frame,
                                 index=int(parts[ep].iloc[frame]["index"]), horizon=horizon,
                                 noise_repeat=repeat, seed=args.seed+len(plan)*1009,
                                 reference=action[frame:frame+50].tolist(), slot_axis=axis.tolist(),
                                 pan_slot_sign=float(np.sign(slot[0]-target_hover[0])),
                                 hover_reference=segment["hover_reference"]))
    config = vars(args).copy()
    config["output_dir"] = str(args.output_dir)
    (args.output_dir / "manifest.json").write_text(json.dumps(dict(config=config, plan=plan), indent=2))
    datasets = {
        "clean": LeRobotDataset("eslab1234/smolvla_rwfm_general_masked575_topgrasp_755ep_v1", root=clean_root,
                                 delta_timestamps={"action": [i/30 for i in range(50)]}, return_uint8=True),
        "branch": LeRobotDataset(branch2_id, root=b2_root,
                                  delta_timestamps={"action": [i/30 for i in range(50)]}, return_uint8=True),
    }
    fields = ["model", "source", "episode", "color", "anchor", "frame", "horizon", "noise_repeat", "seed",
              "hover_reference", "arm_mae_deg", "arm_rmse_deg", "gripper_mae_deg",
              "slot_axis_projection_deg", "pan_toward_slot_deg", "pan_bias_deg"]
    device = torch.device(args.device)
    with (args.output_dir / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        all_predictions = []
        for label, checkpoint in models:
            logger.info("Loading %s: %s (%d action chunks)", label, checkpoint, len(plan))
            policy = SmolVLAPolicy.from_pretrained(checkpoint).to(device).eval()
            stats = load_model_exact_stats(checkpoint, logger)
            # Preserve saved camera renaming and tokenizer settings, particularly
            # 575's top/wrist -> camera1/camera2 mapping.
            processor, postprocessor = make_pre_post_processors(
                policy_cfg=policy.config, pretrained_path=checkpoint
            )
            model_predictions = []
            for start in range(0, len(plan), args.batch_size):
                current = plan[start:start+args.batch_size]
                raw = [datasets[item["source"]][item["index"]] for item in current]
                batch = prepare_torch_batch(raw, processor, device)
                batch.pop("action", None)  # Never supply ground-truth actions to generation.
                noise = []
                for item in current:
                    noise.append(torch.randn(50, 32, generator=torch.Generator().manual_seed(item["seed"])))
                noise = torch.stack(noise).to(device)
                policy.reset()
                with torch.inference_mode():
                    prediction = postprocessor(policy.predict_action_chunk(batch, noise=noise)).cpu().numpy()
                if not np.isfinite(prediction).all():
                    raise ValueError("Non-finite generated actions")
                model_predictions.append(prediction)
                for item, predicted in zip(current, prediction, strict=True):
                    reference = np.array(item["reference"])
                    valid = item["horizon"]
                    error = predicted[:valid]-reference[:valid]
                    row = {key: item[key] for key in fields if key in item}
                    row.update(model=label, arm_mae_deg=float(np.abs(error[:, :5]).mean()),
                               arm_rmse_deg=float(np.sqrt(np.mean(error[:, :5]**2))),
                               gripper_mae_deg=float(np.abs(error[:, 5]).mean()),
                               slot_axis_projection_deg=float((error[:, :5]@np.array(item["slot_axis"])).mean()),
                               pan_toward_slot_deg=float(error[:, 0].mean()*item["pan_slot_sign"]),
                               pan_bias_deg=float(error[:, 0].mean()))
                    writer.writerow(row)
                stream.flush()
                logger.info("%s %d/%d generated", label, min(start+args.batch_size, len(plan)), len(plan))
                del batch, raw, noise, prediction
            all_predictions.append(np.concatenate(model_predictions))
            del policy, processor, postprocessor, stats
            gc.collect()
            torch.cuda.empty_cache()
        np.savez_compressed(args.output_dir / "generated_actions.npz", predictions=np.stack(all_predictions),
                            model_labels=np.array([label for label, _ in models]))
    (args.output_dir / "COMPLETE").write_text("Recorded-observation action generation; no robot rollout or optimizer updates.\n")


if __name__ == "__main__":
    main()
