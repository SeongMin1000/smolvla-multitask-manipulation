"""Inspect or run a native policy in the live scene; no robot hardware or video required."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from queue import SimpleQueue

from lerobot.grad_project.simulation.async_policy import AsyncLiveRollout
from lerobot.grad_project.simulation.camera_editor import CameraEditor, camera_preview
from lerobot.grad_project.simulation.environment import SO101Environment
from lerobot.grad_project.simulation.live_policy import LiveRollout, PolicyWorker
from lerobot.grad_project.simulation.scene import build, resolve


def main():
    import mujoco
    import mujoco.viewer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, help="Existing scene; defaults to its frozen config.json")
    parser.add_argument("--config", type=Path, help="Without --scene, build a fresh scene from this config")
    parser.add_argument(
        "--model", help="Local preset575/865 or checkpoint directory; also selectable with F5/F6"
    )
    parser.add_argument(
        "--processor", type=Path, help="Explicit override; defaults to the selected checkpoint"
    )
    parser.add_argument("--task", type=int, choices=(1, 2), default=2)
    parser.add_argument("--refresh", type=int, default=35)
    parser.add_argument("--control", choices=("sync", "async"), default="sync")
    parser.add_argument(
        "--chunk-size-threshold", type=float, default=0.8,
        help="Async: request when remaining/50 <= threshold",
    )
    parser.add_argument(
        "--latency-ms", type=float, default=120,
        help="Async: assumed minimum response delay, rounded to 30Hz ticks",
    )
    parser.add_argument(
        "--seconds", type=float, default=300, help="Simulation time limit per reset, at most300s"
    )
    parser.add_argument(
        "--save-config",
        type=Path,
        help="Camera save target; defaults to the active project simulation config",
    )
    args = parser.parse_args()
    config_path = args.config or (
        args.scene.parent / "config.json"
        if args.scene
        else resolve("project/config/simulation/so101_dataset_v1.json")
    )
    config = json.loads(config_path.read_text())
    scene_path = args.scene
    if scene_path is None:
        name = datetime.now().strftime("viewer_%Y%m%d_%H%M%S") + f"_{os.getpid()}"
        scene_path = build(config, resolve("var/sim") / name)
    save_path = args.save_config or resolve("project/config/simulation/so101_dataset_v1.json")
    env = SO101Environment(scene_path, config, render=True)
    editor = CameraEditor(env)
    worker = PolicyWorker()
    live = (
        AsyncLiveRollout(env, worker, args.task, args.seconds, args.chunk_size_threshold, args.latency_ms)
        if args.control == "async"
        else LiveRollout(env, worker, args.task, args.refresh, args.seconds)
    )
    model_label = "none"
    selected = {"camera": "top", "play": False, "edit": False}
    events = SimpleQueue()

    def key(code):
        events.put(code)

    def load_model(value):
        nonlocal model_label
        live.reset()
        selected["play"] = selected["edit"] = False
        try:
            plan = worker.load(value, args.processor)
            model_label = str(value) if str(value) in ("575", "865") else Path(value).name
            (scene_path.parent / "live_policy.json").write_text(
                json.dumps(
                    {
                        **plan,
                        "refresh": args.refresh if args.control == "sync" else None,
                        "control": args.control,
                        "chunk": 50,
                        "seed": 1030,
                        "aggregate": "latest_only" if args.control == "async" else None,
                        "remaining_threshold": args.chunk_size_threshold if args.control == "async" else None,
                        "latency_ms": args.latency_ms if args.control == "async" else None,
                    },
                    indent=2,
                ) + "\n"
            )
            print(f"Loading model: {plan['parent']}\nProcessor: {plan['processor']}", flush=True)
            live.status = "Loading model; Space: start when ready"
        except (OSError, ValueError) as exc:
            worker.loading = None
            model_label = "none"
            live.status = f"ERROR: {exc}"
            print(live.status, flush=True)

    if args.model:
        load_model(args.model)
    print("F5=575 / F6=865 / 1=Task1 / 2=Task2 / Space=run,pause / R=reset; no robot hardware")
    print("T=Top / W=Wrist / 3=free3D; no video recording needed")
    print(f"Scene: {scene_path}\nConfig: {config_path}\nInitial motor pose: {env.state().tolist()}")
    print(
        "C=camera edit; arrows=pan/tilt; Q/E=roll; +/-=FOV; J/L=left/right; U/O=up/down; I/K=forward/back; B=undo camera; S=save"
    )
    print(f"Camera save target: {save_path}; fixed views preview the actual 640x480 model observation")
    message = "C: edit actual camera | S: save changes"
    try:
        with mujoco.viewer.launch_passive(
            env.model, env.data, key_callback=key, show_left_ui=False, show_right_ui=False
        ) as viewer:
            viewer.cam.lookat[:] = [0.22, 0, 0.17]
            viewer.cam.distance = 0.85
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -35
            while viewer.is_running():
                frame_start = time.perf_counter()
                save_requested = False
                image = None
                with viewer.lock():
                    while not events.empty():
                        code = events.get()
                        if code in (84, 87, 51):
                            selected["camera"] = {84: "top", 87: "wrist", 51: "free"}[code]
                        elif code in (294, 295):  # GLFW F5/F6
                            load_model("575" if code == 294 else "865")
                        elif code in (49, 50):
                            live.reset(task=code - 48)
                            selected["play"] = False
                        elif code == 32:
                            if not selected["edit"]:
                                if worker.loading is None:
                                    selected["play"] = not selected["play"]
                                else:
                                    live.playing = not live.playing
                        elif code == 82:
                            live.reset()
                            selected["play"] = False
                        elif code == 67 and selected["camera"] != "free":
                            selected["edit"] = not selected["edit"]
                            selected["play"] = False
                            live.playing = False
                            live.invalidate()
                        elif code == 83:
                            save_requested = True
                        elif (
                            selected["edit"]
                            and selected["camera"] != "free"
                            and editor.apply(selected["camera"], code)
                        ):
                            message = "Camera changed (unsaved). S: save | B: restore startup camera"
                    if (
                        worker.loading is not None
                        and worker.loading.done()
                        and live.status.startswith("Loading model")
                    ):
                        try:
                            worker.loading.result()
                            live.status = "Ready | Space: start"
                        except Exception as exc:
                            live.status = f"ERROR: {exc}"
                            print(live.status, flush=True)
                    live.tick()
                    if selected["play"] and worker.loading is None:
                        env.step(config["initial_state"])
                    camera = selected["camera"]
                    if camera == "free":
                        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                    else:
                        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                        viewer.cam.fixedcamid = env.id("camera", camera)
                        image = env.image(camera)
                    if save_requested:
                        try:
                            names = editor.save(save_path, scene_path.parent / "camera_edit_backups")
                            message = "Saved: " + ", ".join(names) if names else "No camera changes to save"
                            print(f"{message} -> {save_path}", flush=True)
                        except (OSError, ValueError, KeyError) as exc:
                            message = f"SAVE FAILED: {exc}"
                            print(message, flush=True)
                    if camera != "free":
                        fov = float(env.model.cam_fovy[env.id("camera", camera)])
                        title = f"{camera.upper()} CAMERA | FOV {fov:.1f}deg | EDIT {'ON' if selected['edit'] else 'OFF'} | 640x480 4:3"
                    else:
                        title = "FREE VIEW | T/W: actual cameras"
                if image is None:
                    viewer.clear_images()
                else:
                    viewport = viewer.viewport
                    if viewport is not None and viewport.width > 0 and viewport.height > 0:
                        rect = mujoco.MjrRect(viewport.left, viewport.bottom, viewport.width, viewport.height)
                        viewer.set_images((rect, camera_preview(image, rect.width, rect.height)))
                details = (
                    f"Model: {model_label} | Task{live.task} | {live.steps / 30:.1f}/{args.seconds:g}s | {live.status}\n"
                    f"F5:575 F6:865 | 1/2:task | Space:run/pause R:reset | T/W/3:view\n{message}"
                )
                viewer.set_texts((100, int(mujoco.mjtGridPos.mjGRID_TOPLEFT), title, details))
                viewer.sync()
                time.sleep(max(0, 1 / 30 - (time.perf_counter() - frame_start)))
    finally:
        if args.control == "async":
            (scene_path.parent / "async_events.json").write_text(json.dumps(live.events, indent=2) + "\n")
        worker.close()
        env.close()


if __name__ == "__main__":
    main()
