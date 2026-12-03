"""Inspect the rebuilt scene locally. No motor/camera hardware is imported."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from lerobot.grad_project.simulation.environment import SO101Environment


def main():
    import mujoco
    import mujoco.viewer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    env = SO101Environment(args.scene, config, render=False)
    selected = {"camera": "top", "play": False, "reset": False}

    def key(code):
        if code in (84, 87, 51):  # T, W, 3
            selected["camera"] = {84: "top", 87: "wrist", 51: "free"}[code]
        elif code == 32:
            selected["play"] = not selected["play"]
        elif code == 82:
            selected["reset"] = True

    print("T=Top / W=Wrist / 3=free3D / Space=hold-pose physics / R=reset; no robot hardware")
    try:
        with mujoco.viewer.launch_passive(env.model, env.data, key_callback=key) as viewer:
            while viewer.is_running():
                with viewer.lock():
                    if selected["reset"]:
                        env.reset()
                        selected["reset"] = False
                    if selected["play"]:
                        env.step(config["initial_state"])
                    camera = selected["camera"]
                    if camera == "free":
                        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                    else:
                        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                        viewer.cam.fixedcamid = env.id("camera", camera)
                viewer.sync()
                time.sleep(1 / 30)
    finally:
        env.close()


if __name__ == "__main__":
    main()
