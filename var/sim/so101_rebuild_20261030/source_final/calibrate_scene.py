"""Diagnose release-height offsets; pre-opening poses cannot uniquely identify a support plane."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lerobot.grad_project.simulation.calibration import COLORS, camera_parameters, project
from lerobot.grad_project.simulation.environment import SO101Environment


def main():
    from scipy.optimize import least_squares

    from lerobot.grad_project.training.goal_contrast_data import OriginalFrames

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    env = SO101Environment(args.scene, cfg, render=False)
    frames = OriginalFrames(args.data_root)
    records = json.loads(args.annotations.read_text())["records"]
    samples = []
    for r in records:
        _, states = frames.episode_actions(r["episode"])
        env.set_pose(states[r["goal"]])
        env.initialize_held(r["color"].lower())
        p = env.block_positions()[r["color"].lower()].copy()
        expected = 0.01 + 0.02 * COLORS.index(r["color"].lower()) if r["task"] == 1 else 0.01
        samples.append(
            {
                "episode": r["episode"],
                "task": r["task"],
                "color": r["color"].lower(),
                "nominal_block_center": p.tolist(),
                "nominal_table_height_estimate": float(p[2] - expected),
            }
        )
    env.close()
    stack_rows = [s for s in samples if s["task"] == 1]
    table = float(np.median([s["nominal_table_height_estimate"] for s in stack_rows]))
    xy = np.median([s["nominal_block_center"][:2] for s in stack_rows], axis=0)
    corners = np.array(
        [
            [xy[0] - 0.05, xy[1] - 0.10, table],
            [xy[0] - 0.05, xy[1] + 0.10, table],
            [xy[0] + 0.05, xy[1] + 0.10, table],
            [xy[0] + 0.05, xy[1] - 0.10, table],
            [0, 0, 0],
        ]
    )
    pixels = np.array([[232, 223], [407, 221], [415, 302], [227, 303], [320, 70]])
    prior = cfg["cameras"]["top"]
    initial = np.r_[prior["opencv_rvec"], prior["opencv_tvec"], np.log(prior["focal_px"])]

    def residual(p):
        r = project(corners, camera_parameters(p)) - pixels
        r[4] *= 0.3
        return np.r_[r.ravel(), 5 * (p[-1] - initial[-1])]

    fitted = least_squares(
        residual,
        initial,
        bounds=([-np.inf] * 6 + [np.log(300)], [np.inf] * 6 + [np.log(1800)]),
        max_nfev=1000,
    )
    goals = {"stack": [*xy, table + 0.01]}
    for color in COLORS:
        goals[color] = np.median(
            [s["nominal_block_center"] for s in samples if s["task"] == 0 and s["color"] == color], axis=0
        ).tolist()
    report = {
        "candidate_table_height_if_zero_release_clearance_m": table,
        "support_plane_identified": False,
        "table_height_by_color": {
            c: float(np.median([s["nominal_table_height_estimate"] for s in stack_rows if s["color"] == c]))
            for c in COLORS
        },
        "camera_parameters": camera_parameters(fitted.x),
        "goals": goals,
        "target_center_m": [*xy, table + 0.0002],
        "pixel_residual_weighted": residual(fitted.x).tolist(),
        "manual_base_pixel": [320, 70],
        "target_inner_pixels": pixels[:4].tolist(),
        "assumptions": "Conditional candidate only: pre-opening block heights confound support height with release clearance and grasp offset. No automatic adoption. Nominal CAD/sensor angles and inferred in-hand pose;2cm layers;20x10cm target;estimated base pixel. NOT measured physical calibration. No policy outputs used.",
        "samples": samples,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
