"""Estimate CAD/encoder zero alignment from robot silhouettes across recorded poses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lerobot.grad_project.simulation.environment import SO101Environment
from lerobot.grad_project.simulation.fit_views import overlap, purple


def main():
    import cv2
    import mujoco
    from scipy.optimize import differential_evolution, minimize

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    rows = json.loads((args.observations / "observations.json").read_text())["frames"]
    env = SO101Environment(args.scene, cfg, render=False)
    env.renderer = mujoco.Renderer(env.model, height=120, width=160)

    def mask(image):
        result = purple(image)
        result[:15] = False
        return result

    targets = [
        mask(
            cv2.resize(
                cv2.imread(str(args.observations / f"ep{r['episode']}_f{r['frame']}_top.png"))[..., ::-1],
                (160, 120),
            )
        )
        for r in rows
    ]
    train = [i for i, r in enumerate(rows) if r["episode"] in (625, 745, 805)]

    def scores(offsets, indices):
        values = []
        for i in indices:
            q = np.array(rows[i]["state"], dtype=float)
            q[:5] += offsets
            env.set_pose(q)
            values.append(overlap(mask(env.image("top")), targets[i]))
        return values

    before = scores(np.zeros(5), range(len(rows)))
    calls = 0

    def objective(offsets):
        nonlocal calls
        values = scores(offsets, train)
        calls += 1
        if calls % 100 == 0:
            print(
                f"offset evaluations={calls} trainIoU={np.mean(values):.4f} offsets={np.round(offsets, 2)}",
                flush=True,
            )
        return 1 - np.mean(values) + 0.00001 * np.square(offsets).sum()

    bounds = [(-25, 25)] * 5
    result = differential_evolution(objective, bounds, seed=1030, popsize=6, maxiter=24, polish=False)
    local = minimize(
        objective, result.x, method="Powell", bounds=bounds, options={"maxfev": 350, "xtol": 0.025}
    )
    if local.fun < result.fun:
        result = local
    after = scores(result.x, range(len(rows)))
    report = {
        "offsets_degrees": result.x.tolist(),
        "fit_episodes": [625, 745, 805],
        "evaluations": calls,
        "rows": [
            {
                "episode": r["episode"],
                "frame": r["frame"],
                "fit": i in train,
                "before_IoU": before[i],
                "after_IoU": after[i],
            }
            for i, r in enumerate(rows)
        ],
        "status": "Image-derived CAD/encoder alignment; not uniquely identified physical joint zeros or policy efficacy",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    env.close()


if __name__ == "__main__":
    main()
