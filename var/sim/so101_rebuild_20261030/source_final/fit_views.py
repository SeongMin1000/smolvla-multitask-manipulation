"""Bounded silhouette camera fitting against recorded poses, never policy outcomes."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.simulation.calibration import (
    block_detections,
    camera_parameters,
    project,
    table_intersections,
)
from lerobot.grad_project.simulation.environment import SO101Environment


def purple(image):
    import cv2

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    return cv2.inRange(hsv, (126, 65, 25), (145, 255, 255)) > 0


def object_mask(image, color):
    import cv2

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    bounds = {
        "red": [(0, 70, 25, 12, 255, 255), (170, 70, 25, 179, 255, 255)],
        "yellow": [(17, 80, 40, 43, 255, 255)],
        "wood": [(8, 20, 40, 38, 140, 240)],
        "green": [(40, 45, 20, 95, 255, 255)],
        "blue": [(95, 60, 20, 125, 255, 200)],
    }
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo_h, lo_s, lo_v, hi_h, hi_s, hi_v in bounds[color.lower()]:
        mask |= cv2.inRange(hsv, (lo_h, lo_s, lo_v), (hi_h, hi_s, hi_v))
    return mask > 0


def background_masks(image):
    import cv2

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    region = np.zeros(hsv.shape[:2], dtype=bool)
    region[hsv.shape[0] // 2 :, hsv.shape[1] // 3 :] = True
    return (
        (hsv[..., 1] < 95) & (hsv[..., 2] < 80) & region,
        (hsv[..., 1] < 80) & (hsv[..., 2] > 130) & region,
    )


def overlap(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


def look_at(position, target, roll):
    forward = np.asarray(target) - np.asarray(position)
    forward /= np.linalg.norm(forward)
    hint = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, hint)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    x = np.cos(roll) * right + np.sin(roll) * up
    y = -np.sin(roll) * right + np.cos(roll) * up
    return np.stack([x, y, -forward], axis=1)


def fit(args):
    import cv2
    import mujoco
    from scipy.optimize import differential_evolution, minimize
    from scipy.spatial.transform import Rotation

    cfg = json.loads(args.config.read_text())
    rows = json.loads((args.observations / "observations.json").read_text())["frames"]
    starts = {r["episode"]: r for r in rows if r["frame"] == 0}
    if not args.all_frames:
        rows = [r for r in rows if r["frame"] == 0]
    env = SO101Environment(args.scene, cfg, render=False)
    env.renderer = mujoco.Renderer(env.model, height=120, width=160)
    camera_id = env.id("camera", args.camera)
    images = [
        cv2.resize(
            cv2.imread(str(args.observations / f"ep{r['episode']}_f{r['frame']}_{args.camera}.png"))[
                ..., ::-1
            ],
            (160, 120),
        )
        for r in rows
    ]

    def robot_mask(image):
        mask = purple(image)
        if args.camera == "top":
            mask[:15] = False  # The real carpet can have purple chroma; it is not robot geometry.
        return mask

    targets = [robot_mask(im) for im in images]
    objects = [object_mask(im, r["color"]) for im, r in zip(images, rows, strict=True)]
    backgrounds = [background_masks(im) for im in images]
    blocks = []
    for row in rows:
        initial = json.loads(json.dumps(cfg["initial_blocks"]))
        top_image = cv2.imread(str(args.observations / f"ep{row['episode']}_f0_top.png"))[..., ::-1]
        for color, detection in block_detections(top_image).items():
            center = table_intersections([detection["pixel"]], cfg["cameras"]["top"], 0.02)[0]
            center[2] = cfg["table"]["height_m"] + 0.0101
            initial[color]["position"] = center.tolist()
        blocks.append(initial)
    # Three diverse poses used for fit; other three are held-out geometry diagnostics.
    train = [i for i, r in enumerate(rows) if r["episode"] in (625, 745, 805)]

    def set_observation(i):
        row = rows[i]
        if cfg.get("held_object_local_m") is not None:
            env.reset(row["state"], blocks[i])
            env.initialize_held(row["color"].lower())
            return
        env.reset(starts[row["episode"]]["state"], blocks[i])
        body = env.id("body", "gripper")
        before_rotation = env.data.xmat[body].reshape(3, 3).copy()
        offset = before_rotation.T @ (
            np.array(blocks[i][row["color"].lower()]["position"]) - env.data.xpos[body]
        )
        env.set_pose(row["state"])
        if row["frame"] > 0:
            first = env.block_joints[row["color"].lower()]
            env.data.qpos[first : first + 3] = (
                env.data.xpos[body] + env.data.xmat[body].reshape(3, 3) @ offset
            )
            env.mj.mj_forward(env.model, env.data)

    before = []
    for i, _r in enumerate(rows):
        set_observation(i)
        before.append(overlap(robot_mask(env.image(args.camera)), targets[i]))
    calls, began = 0, time.monotonic()

    if args.camera == "top":
        c = cfg["cameras"]["top"]
        initial = np.r_[c["opencv_rvec"], c["opencv_tvec"], np.log(c["focal_px"])]
        spans = np.array([0.20, 0.20, 0.20, 0.08, 0.12, 0.15, 0.22])
        bounds = list(zip(initial - spans, initial + spans, strict=True))

        def convert(p):
            camera = camera_parameters(p)
            axes = np.array(camera["xyaxes"]).reshape(2, 3)
            rotation = np.stack([axes[0], axes[1], np.cross(*axes)], axis=1)
            return camera, rotation
    else:
        # A gripper-mounted camera looking toward the grasp region. Position in metres.
        bounds = [
            (-0.04, 0.04),
            (-0.055, 0.055),
            (-0.035, 0.04),
            (-0.005, 0.035),
            (-0.02, 0.02),
            (-0.7, 0.7),
            (35, 110),
        ]

        def convert(p):
            rotation = look_at(p[:3], [p[3], p[4], -0.105], p[5])
            return {
                "position": list(p[:3]),
                "xyaxes": rotation[:, :2].T.ravel().tolist(),
                "fovy": float(p[6]),
            }, rotation

    def apply(p):
        camera, rotation = convert(p)
        env.model.cam_pos[camera_id] = camera["position"]
        quat = Rotation.from_matrix(rotation).as_quat()
        env.model.cam_quat[camera_id] = np.r_[quat[3], quat[:3]]
        env.model.cam_fovy[camera_id] = camera["fovy"]
        return camera

    def objective(p):
        nonlocal calls
        apply(p)
        scores = []
        for i in train:
            set_observation(i)
            image = env.image(args.camera)
            score = overlap(robot_mask(image), targets[i])
            if args.camera == "wrist":
                dark, white = background_masks(image)
                target_dark, target_white = backgrounds[i]
                dark_score = overlap(dark, target_dark) if (dark | target_dark).any() else 1.0
                score = (
                    0.35 * score
                    + 0.35 * overlap(object_mask(image, rows[i]["color"]), objects[i])
                    + 0.20 * dark_score
                    + 0.10 * overlap(white, target_white)
                )
            scores.append(score)
        calls += 1
        if calls % 50 == 0:
            print(
                f"{args.camera} evaluations={calls} IoU={np.mean(scores):.4f} elapsed={time.monotonic() - began:.1f}s",
                flush=True,
            )
        loss = 1 - np.mean(scores)
        if args.camera == "top":
            ruler = json.loads(
                (lerobot_root() / "project/config/ruler_calibration_samples_record.json").read_text()
            )["samples"]
            xyz = [[*r["robot_xy_m"], r["robot_z_m"]] for r in ruler]
            observed = np.array([r["pixel"] for r in ruler])
            loss += 0.015 * np.linalg.norm(project(xyz, convert(p)[0]) - observed, axis=1).mean()
        return loss

    if args.camera == "top":
        result = minimize(
            objective,
            initial,
            method="Powell",
            bounds=bounds,
            options={"maxfev": args.max_evaluations, "xtol": 0.0005, "ftol": 0.0001},
        )
    else:
        # Fixed seed/budget; matching geometry only, no policy or task-success tuning.
        result = differential_evolution(
            objective,
            bounds,
            seed=1030,
            maxiter=args.max_evaluations // 56 - 1,
            popsize=8,
            polish=False,
            workers=1,
        )
        local = minimize(
            objective, result.x, method="Powell", bounds=bounds, options={"maxfev": 200, "xtol": 0.0005}
        )
        if local.fun < result.fun:
            result = local
    camera = apply(result.x)
    after = []
    for i, _row in enumerate(rows):
        set_observation(i)
        after.append(overlap(robot_mask(env.image(args.camera)), targets[i]))
    env.close()
    report = {
        "camera": args.camera,
        "camera_parameters": camera,
        "evaluations": calls,
        "fit_episodes": [rows[i]["episode"] for i in train],
        "diagnostics": [
            {
                "episode": r["episode"],
                "frame": r["frame"],
                "fit": i in train,
                "purple_IoU_before": before[i],
                "purple_IoU_after": after[i],
            }
            for i, r in enumerate(rows)
        ],
        "status": "Geometric silhouette fit, not full photometric/physical/digital-twin validation",
        "seconds": time.monotonic() - began,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--camera", choices=("top", "wrist"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-evaluations", type=int, default=600)
    parser.add_argument("--all-frames", action="store_true")
    args = parser.parse_args()
    fit(args)


if __name__ == "__main__":
    main()
