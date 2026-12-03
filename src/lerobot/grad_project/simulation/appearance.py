"""Fit rendered RGB to visible dataset surfaces; never a policy-success score.

Material RGBA is a renderer parameter, not a measured camera RGB or reflectance.
Fit Top views of clean episodes 0/353; report 20/400 separately. Wrist camera
white balance, textures and spatial illumination remain independent limitations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lerobot.grad_project.simulation.calibration import COLORS, block_detections, table_intersections
from lerobot.grad_project.simulation.environment import SO101Environment
from lerobot.grad_project.simulation.fit_views import object_mask, purple
from lerobot.grad_project.simulation.scene import build


def real_samples(image):
    import cv2

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    masks = {}
    for color, detection in block_detections(image, roi_y=(40, 420)).items():
        area = np.zeros(image.shape[:2], np.uint8)
        cv2.fillConvexPoly(area, np.rint(detection["rect_pixels"]).astype(np.int32), 1)
        area = cv2.erode(area, np.ones((5, 5), np.uint8)) > 0
        masks[color] = area & object_mask(image, color)
    masks["robot"] = purple(image)
    masks["robot"][:50] = False
    masks["robot"] = cv2.erode(masks["robot"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    region = np.zeros(image.shape[:2], bool)
    region[100:410, 60:580] = True
    masks["board"] = region & (hsv[..., 1] < 50) & (hsv[..., 2] > 110)
    region[:] = False
    region[185:350, 185:450] = True
    masks["border"] = region & (hsv[..., 1] < 130) & (hsv[..., 2] < 80)
    return {key: image[mask] for key, mask in masks.items() if mask.sum() >= 30}


def rendered_samples(env, camera="top"):
    import cv2
    import mujoco

    image = env.image(camera)
    env.renderer.enable_segmentation_rendering()
    try:
        segmentation = env.renderer.render().copy()
    finally:
        env.renderer.disable_segmentation_rendering()
    ids = segmentation[..., 0]
    is_geom = segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    groups = {c: [env.id("geom", "block_" + c + "_geom")] for c in COLORS}
    groups["board"] = [env.id("geom", "table")]
    groups["border"] = [env.id("geom", "target_" + s) for s in ("back", "front", "left", "right")]
    groups["robot"] = [
        i
        for i in range(env.model.ngeom)
        if env.model.geom_group[i] == 2
        and env.model.geom_dataid[i] >= 0
        and not env.model.mesh(env.model.geom_dataid[i]).name.startswith("sts")
    ]
    samples = {}
    for key, group in groups.items():
        mask = (is_geom & np.isin(ids, group)).astype(np.uint8)
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
        if mask.sum() >= 30:
            samples[key] = image[mask]
    return samples


def stats(samples):
    return {
        key: {
            "pixels": len(values),
            "median_rgb": np.median(values, axis=0).tolist(),
            "p10_rgb": np.percentile(values, 10, axis=0).tolist(),
            "p90_rgb": np.percentile(values, 90, axis=0).tolist(),
            "clipped_channel_fraction": float(np.mean(values >= 254)),
        }
        for key, values in samples.items()
    }


def main():
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(args.config.read_text())
    env = SO101Environment(build(cfg, args.output_dir / "fit_scene"), cfg)
    rows = [
        r
        for r in json.loads((args.observations / "clean_reference_observations.json").read_text())
        if r["frame"] == 0
    ]
    actual, blocks = {}, {}
    for row in rows:
        e = row["episode"]
        im = np.array(Image.open(args.observations / f"clean_ep{e}_f0_top.png").convert("RGB"))
        actual[e] = stats(real_samples(im))
        blocks[e] = json.loads(json.dumps(cfg["initial_blocks"]))
        for color, detection in block_detections(im, roi_y=(40, 420)).items():
            point = table_intersections([detection["pixel"]], cfg["cameras"]["top"], 0.02)[0]
            point[2] = 0.0101
            blocks[e][color]["position"] = point.tolist()
    train = [r for r in rows if r["episode"] in (0, 353)]

    def measure(selected):
        result = {}
        for row in selected:
            env.reset(row["state"], blocks[row["episode"]])
            result[row["episode"]] = stats(rendered_samples(env))
        return result

    before = measure(rows)
    history = []
    try:
        for iteration in range(8):
            predicted = measure(train)
            errors = {}
            for key in ("board", "border", "robot", *COLORS):
                episodes = [
                    r["episode"]
                    for r in train
                    if key in actual[r["episode"]] and key in predicted[r["episode"]]
                ]
                if not episodes:
                    continue
                target = np.mean([actual[e][key]["median_rgb"] for e in episodes], axis=0)
                current = np.mean([predicted[e][key]["median_rgb"] for e in episodes], axis=0)
                errors[key] = float(np.mean(abs(current - target)))
                cfg["materials"][key][:3] = np.clip(
                    np.array(cfg["materials"][key][:3]) * target / np.maximum(current, 1), 0.003, 0.98
                ).tolist()
                if key == "robot":
                    for i in range(env.model.ngeom):
                        if (
                            env.model.geom_group[i] == 2
                            and env.model.geom_dataid[i] >= 0
                            and not env.model.mesh(env.model.geom_dataid[i]).name.startswith("sts")
                        ):
                            env.model.geom_rgba[i] = cfg["materials"][key]
                else:
                    env.model.mat_rgba[env.id("material", key)] = cfg["materials"][key]
            history.append({"iteration": iteration, "mean_abs_channel_error": errors})
        after = measure(rows)
        cfg["appearance_status"] = (
            "Top median-RGB fit on clean ep0/353; ep20/400 diagnostic. Image colors, not physical reflectance. Wrist white balance/textures/lighting remain approximate."
        )
        (args.output_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        report = {
            "fit_episodes": [0, 353],
            "check_episodes": [20, 400],
            "actual_top": actual,
            "before_top": before,
            "after_top": after,
            "materials_rgba": cfg["materials"],
            "history": history,
            "scope": "Appearance calibration only. Pixel medians are view-dependent. No policy evaluation.",
        }
        (args.output_dir / "appearance_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"output": str(args.output_dir), "final_fit_errors": history[-1]}, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
