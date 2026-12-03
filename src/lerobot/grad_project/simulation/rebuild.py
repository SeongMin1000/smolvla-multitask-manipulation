"""Render actual recorded-pose comparisons and replay expert commands in a new scene."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.simulation.calibration import COLORS, block_detections, table_intersections
from lerobot.grad_project.simulation.environment import SO101Environment
from lerobot.grad_project.simulation.fit_views import overlap, purple
from lerobot.grad_project.simulation.scene import build, resolve


def initial_objects(row, config, observations):
    from PIL import Image

    image = np.array(Image.open(observations / f"ep{row['episode']}_f0_top.png").convert("RGB"))
    detections = block_detections(image)
    blocks = json.loads(json.dumps(config["initial_blocks"]))
    preceding = COLORS[: COLORS.index(row["color"].lower())] if row["task"] == 1 else ()
    for color in COLORS:
        if color in preceding:
            # Task2 initial tower inferred from task/color order, not measured 3D ground truth.
            center = np.array(config["goals"]["stack"], dtype=float)
            center[2] = config["table"]["height_m"] + 0.0101 + 0.02 * COLORS.index(color)
            blocks[color]["position"] = center.tolist()
        elif color in detections:
            center = table_intersections(
                [detections[color]["pixel"]], config["cameras"]["top"], config["table"]["height_m"] + 0.02
            )[0]
            center[2] = config["table"]["height_m"] + 0.0101
            corners = table_intersections(
                detections[color]["rect_pixels"], config["cameras"]["top"], config["table"]["height_m"] + 0.02
            )
            edge = corners[1] - corners[0]
            blocks[color] = {"position": center.tolist(), "yaw_rad": float(np.arctan2(edge[1], edge[0]))}
    return blocks


def static_comparisons(env, cfg, observations, output):
    from PIL import Image, ImageDraw

    rows = json.loads((observations / "observations.json").read_text())["frames"]
    starts = {r["episode"]: r for r in rows if r["frame"] == 0}
    metrics, tiles = [], []
    for row in rows:
        blocks = initial_objects(starts[row["episode"]], cfg, observations)
        env.reset(starts[row["episode"]]["state"], blocks)
        body = env.id("body", "gripper")
        color = row["color"].lower()
        rotation = env.data.xmat[body].reshape(3, 3).copy()
        relative = rotation.T @ (np.array(blocks[color]["position"]) - env.data.xpos[body])
        env.set_pose(row["state"])
        if cfg.get("held_object_local_m") is not None:
            env.initialize_held(color)
        elif row["frame"] > 0:
            first = env.block_joints[color]
            env.data.qpos[first : first + 3] = (
                env.data.xpos[body] + env.data.xmat[body].reshape(3, 3) @ relative
            )
            env.mj.mj_forward(env.model, env.data)
        page = Image.new("RGB", (1280, 1020), "white")
        draw = ImageDraw.Draw(page)
        for i, camera in enumerate(("top", "wrist")):
            actual_path = observations / f"ep{row['episode']}_f{row['frame']}_{camera}.png"
            actual = Image.open(actual_path).convert("RGB")
            predicted = env.image(camera)
            sim_path = output / f"ep{row['episode']}_f{row['frame']}_{camera}_sim.png"
            Image.fromarray(predicted).save(sim_path)
            page.paste(actual, (0, 30 + 490 * i))
            page.paste(Image.fromarray(predicted), (640, 30 + 490 * i))
            draw.text((5, 5 + 490 * i), f"REAL ep{row['episode']} f{row['frame']} {camera}", fill="black")
            draw.text((645, 5 + 490 * i), "SIM static pose / estimated object pose", fill="black")
            metrics.append(
                {
                    "episode": row["episode"],
                    "frame": row["frame"],
                    "camera": camera,
                    "purple_IoU": overlap(purple(np.array(actual)), purple(predicted)),
                    "actual_sha256": hashlib.sha256(actual_path.read_bytes()).hexdigest(),
                    "sim_image": sim_path.name,
                }
            )
        path = output / f"comparison_ep{row['episode']}_f{row['frame']}.jpg"
        page.save(path, quality=90)
        tiles.append(path)
    with (output / "static_comparison_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    # A portable local artifact; no web service, remote upload or network requests.
    html = "<!doctype html><meta charset='utf-8'><title>SO101 dataset / MuJoCo</title><style>body{font-family:sans-serif;background:#eee;margin:20px}img{width:100%;max-width:1280px}p{max-width:1000px}</style><h1>Dataset / MuJoCo geometry comparison</h1><p>DRAFT: static recorded joint poses; object poses inferred from top view and a rigid grasp assumption. These pictures are not physical replay or policy evaluation. Dynamics and visual matching require separate validation.</p>"
    for path in tiles:
        html += f"<h2>{path.stem}</h2><img src='data:image/jpeg;base64,{base64.b64encode(path.read_bytes()).decode()}'>"
    (output / "comparison.html").write_text(html)
    return metrics


def replay(env, cfg, observations, output, episode, start_in_hand=False):
    """Only reset from GT once, then advance physics from recorded commands."""
    import cv2

    from lerobot.grad_project.training.goal_contrast_data import OriginalFrames

    manifest = json.loads((observations / "observations.json").read_text())
    row = next(r for r in manifest["frames"] if r["episode"] == episode and r["frame"] == 0)
    frames = OriginalFrames(manifest["data_root"])
    actions, states = frames.episode_actions(episode)
    start = 0
    if start_in_hand:
        holding = (actions[:, 5] <= 5) & (states[:, 5] >= 10) & (states[:, 5] <= 30)
        starts = np.flatnonzero(np.convolve(holding.astype(int), np.ones(5, dtype=int), mode="valid") == 5)
        if not len(starts):
            raise RuntimeError("No closed-command/blocked-jaw initial condition for this replay")
        start = int(starts[0])
    env.reset(states[start], initial_objects(row, cfg, observations))
    if start_in_hand:
        env.initialize_held(row["color"].lower())
    video_path = output / f"expert_replay_ep{episode}.mp4"
    video = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 480))
    if not video.isOpened():
        raise RuntimeError("Video encoder unavailable")
    rows, positions = [], []
    color = row["color"].lower()
    metadata = frames.episodes.loc[episode]
    key = "observation.images.top"
    reference_path = frames.root / frames.info["video_path"].format(
        video_key=key,
        chunk_index=int(metadata[f"videos/{key}/chunk_index"]),
        file_index=int(metadata[f"videos/{key}/file_index"]),
    )
    offset = float(metadata[f"videos/{key}/from_timestamp"])
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "2",
        "-c:v",
        "libdav1d",
        "-i",
        str(reference_path),
        "-ss",
        f"{offset + start / 30:.9f}",
        "-frames:v",
        str(len(actions) - start),
        "-threads",
        "2",
        "-pix_fmt",
        "rgb24",
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    (output / f"reference_decode_ep{episode}.json").write_text(json.dumps(command, indent=2) + "\n")
    decoder_log = (output / f"reference_decode_ep{episode}.log").open("w")
    reference = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=decoder_log)
    try:
        for tick in range(start, len(actions)):
            action = actions[tick]
            current = env.step(action)
            blocks = env.block_positions()
            raw = reference.stdout.read(640 * 480 * 3)
            if len(raw) != 640 * 480 * 3:
                raise RuntimeError("Reference video ended before recorded commands")
            real = np.frombuffer(raw, dtype=np.uint8).reshape(480, 640, 3)
            rendered = env.image("top")
            video.write(np.concatenate([real, rendered], axis=1)[..., ::-1])
            positions.append(blocks[color])
            rows.append(
                {
                    "frame": tick,
                    "time_s": env.data.time,
                    "arm_tracking_rmse_deg": float(np.sqrt(np.mean((current[:5] - states[tick, :5]) ** 2))),
                    "gripper_sim_0_100": float(current[5]),
                    "gripper_recorded_0_100": float(states[tick, 5]),
                    "held_color": color,
                    "block_x_m": blocks[color][0],
                    "block_y_m": blocks[color][1],
                    "block_z_m": blocks[color][2],
                    "contacts": env.data.ncon,
                }
            )
    finally:
        video.release()
        reference.stdout.close()
        if reference.poll() is None:
            reference.terminate()
        reference.wait(timeout=10)
        decoder_log.close()
    with (output / f"expert_replay_ep{episode}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "episode": episode,
        "start_frame": start,
        "initial_in_hand_assumption": start_in_hand,
        "steps": len(rows),
        "simulation_seconds": env.data.time,
        "mean_arm_tracking_rmse_deg": float(np.mean([r["arm_tracking_rmse_deg"] for r in rows])),
        "target_block_max_height_m": float(np.array(positions)[:, 2].max()),
        "target_block_final_xyz_m": positions[-1].tolist(),
        "block_above_4cm_at_some_point": bool(
            np.array(positions)[:, 2].max() > cfg["table"]["height_m"] + 0.04
        ),
        "height_is_not_pickup_success": True,
        "reference_video_backend": "FFmpeg libdav1d AV1 RGB visual reference only; not policy observation or numeric state",
        "ground_truth_resets_after_initialization": 0,
        "automatic_block_attachment": False,
        "policy_efficacy_claim": False,
    }
    (output / f"expert_replay_ep{episode}.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def clean_comparisons(env, cfg, observations, output):
    """Clear completed-task views for scene inspection, never success evidence."""
    from PIL import Image, ImageDraw

    source = observations / "clean_reference_observations.json"
    if not source.exists():
        return
    for row in json.loads(source.read_text()):
        if row["frame"] == 0:
            continue
        e, f = row["episode"], row["frame"]
        actual = np.array(Image.open(observations / f"clean_ep{e}_f{f}_top.png").convert("RGB"))
        detections = block_detections(actual)
        blocks = json.loads(json.dumps(cfg["initial_blocks"]))
        if e < 353:
            for color, detection in detections.items():
                position = table_intersections(
                    [detection["pixel"]], cfg["cameras"]["top"], cfg["table"]["height_m"] + 0.02
                )[0]
                position[2] = cfg["table"]["height_m"] + 0.01
                blocks[color]["position"] = position.tolist()
        elif "blue" in detections:
            xy = table_intersections(
                [detections["blue"]["pixel"]], cfg["cameras"]["top"], cfg["table"]["height_m"] + 0.10
            )[0]
            for i, color in enumerate(COLORS):
                blocks[color]["position"] = [*xy[:2], cfg["table"]["height_m"] + 0.01 + 0.02 * i]
        env.reset(row["state"], blocks)
        rendered = env.image("top")
        page = Image.new("RGB", (1280, 510), "white")
        page.paste(Image.fromarray(actual), (0, 30))
        page.paste(Image.fromarray(rendered), (640, 30))
        draw = ImageDraw.Draw(page)
        draw.text((5, 5), f"REAL clean ep{e} f{f}", fill="black")
        draw.text((645, 5), "SIM geometry snapshot; object poses fitted to image", fill="black")
        page.save(output / f"clean_comparison_ep{e}.jpg", quality=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("project/config/simulation/so101_dataset_v1.json")
    )
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replay-episode", type=int, action="append", default=[])
    parser.add_argument("--start-in-hand", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(resolve(args.config).read_text())
    output = args.output_dir.resolve()
    scene = build(cfg, output)
    env = SO101Environment(scene, cfg)
    try:
        metrics = static_comparisons(env, cfg, args.observations.resolve(), output)
        clean_comparisons(env, cfg, args.observations.resolve(), output)
        reports = [
            replay(env, cfg, args.observations.resolve(), output, episode, args.start_in_hand)
            for episode in args.replay_episode
        ]
        result = {
            "state": "draft environment built and rendered",
            "static_observation_pairs": len(metrics) // 2,
            "replays": reports,
            "config_sha256": hashlib.sha256(resolve(args.config).read_bytes()).hexdigest(),
            "root": str(lerobot_root()),
            "real_world_validation": False,
            "closed_loop_policy_evaluation_ready": False,
            "next_gate": "Expert replay must reproduce contact/placement and visual alignment must be checked before policy ranking",
        }
        (output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
