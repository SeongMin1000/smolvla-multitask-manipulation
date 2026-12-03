"""Current-dataset camera fit from held-block image tracks and recorded joint poses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lerobot.grad_project.simulation.calibration import block_detections, camera_parameters, project
from lerobot.grad_project.simulation.environment import SO101Environment


def main():
    from PIL import Image
    from scipy.optimize import least_squares

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interleaved-split", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    env = SO101Environment(args.scene, cfg, render=False)
    rows = json.loads((args.observations / "observations.json").read_text())["frames"]
    correspondences = []
    rejected = []
    for row in rows:
        if row["frame"] == 0:
            continue  # Initial jaw may still be closing; use the transport/descent poses.
        image = np.array(
            Image.open(args.observations / f"ep{row['episode']}_f{row['frame']}_top.png").convert("RGB")
        )
        detections = block_detections(image)
        if row["color"].lower() not in detections:
            continue
        env.set_pose(row["state"])
        body = env.id("body", "gripper")
        center = env.data.xpos[body] + env.data.xmat[body].reshape(3, 3) @ np.array(
            cfg["held_object_local_m"]
        )
        pixel = detections[row["color"].lower()]["pixel"]
        if np.linalg.norm(project([center], cfg["cameras"]["top"])[0] - pixel) > 100:
            rejected.append(
                {
                    "episode": row["episode"],
                    "frame": row["frame"],
                    "pixel": pixel,
                    "reason": "Color component outside100px prior kinematic projection gate; likely occlusion/background",
                }
            )
            continue
        correspondences.append({**row, "xyz_m": center.tolist(), "pixel": pixel})
    env.close()
    xyz = np.array([r["xyz_m"] for r in correspondences])
    uv = np.array([r["pixel"] for r in correspondences])
    train = np.array(
        [
            r["episode"] % 5 != 0 if args.interleaved_split else r["episode"] in (625, 745, 805)
            for r in correspondences
        ]
    )
    if train.sum() < 6 or (~train).sum() < 4:
        raise RuntimeError("Insufficient geometry fit/check correspondences")

    def error(params):
        return (project(xyz[train], camera_parameters(params)) - uv[train]).ravel()

    choices = []
    for focal in (400, 600, 900, 1300):
        prior = cfg["cameras"]["top"]
        initial = np.r_[prior["opencv_rvec"], prior["opencv_tvec"], np.log(focal)]
        lower = [-np.inf] * 6 + [np.log(300)]
        upper = [np.inf] * 6 + [np.log(1800)]
        fit = least_squares(error, initial, bounds=(lower, upper), loss="soft_l1", f_scale=4, max_nfev=800)
        camera = camera_parameters(fit.x)
        if 200 < camera["focal_px"] < 2500 and camera["position"][2] > 0.15:
            choices.append(fit)
    if not choices:
        raise RuntimeError("No plausible camera solution; preserve existing calibration")
    result = min(choices, key=lambda r: np.mean(error(r.x) ** 2))
    camera = camera_parameters(result.x)
    errors = np.linalg.norm(project(xyz, camera) - uv, axis=1)
    report = {
        "camera_parameters": camera,
        "assumption": "CAD joint poses and fixed in-hand local center; color-mask centers may be biased by occlusion; not independent physical calibration",
        "fit_mean_px": float(errors[train].mean()),
        "check_mean_px": float(errors[~train].mean()),
        "check_max_px": float(errors[~train].max()),
        "rejected_color_components": rejected,
        "correspondences": [
            {**r, "fit": bool(t), "error_px": float(e)}
            for r, t, e in zip(correspondences, train, errors, strict=True)
        ],
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "correspondences"}, indent=2))


if __name__ == "__main__":
    main()
