"""Automatic five-block expert: physical OSC actions, paired tasks, auditable failures.

No learned policy, welding or post-reset object-state forcing is used. Oracle
geometry controls the demonstrator only. Training inputs are RGB and state8.
"""

import argparse
import hashlib
import html
import json
from importlib.metadata import version
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
from robosuite.utils import transform_utils as T

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.simulation.collect_custom_goal_pair import control, state_vector
from lerobot.grad_project.simulation.five_block_goal_pair import DEFAULT_CONFIG, make_env

CAMERAS = ("agentview", "robot0_eye_in_hand")
DOWN = np.diag([-1., 1., -1.])


class DemoFailure(RuntimeError):
    pass


class Collector:
    def __init__(self, env, task, seed, output, render, name=None,
                 grasp_yaw_degrees=0., grasp_yaw_zones=(), stack_release_clearance=.001,
                 slot_placement_yaw_degrees=0., stream_images=False, stream_compression=3,
                 stream_batch_frames=1):
        self.env, self.task, self.seed, self.output, self.render = env, task, seed, output, render
        self.fps = int(getattr(env, 'control_freq', 20))
        self.stream_batch_frames = stream_batch_frames
        self.pending_images = {cam: [] for cam in CAMERAS}
        self.name = name or f"{task}_{seed:06d}"
        self.grasp_yaw_degrees = grasp_yaw_degrees
        self.grasp_yaw_zones = tuple(grasp_yaw_zones)
        self.stack_release_clearance = stack_release_clearance
        self.slot_placement_yaw_degrees = slot_placement_yaw_degrees
        if slot_placement_yaw_degrees and not np.isclose(env.half[0], env.half[1]):
            raise ValueError('Quarter-turn placement requires square block footprint')
        self.obs = env.reset()
        self.initial = env.sim.get_state().flatten().copy()
        self.initial_hash = hashlib.sha256(self.initial.tobytes()).hexdigest()
        self.image_hash = (hashlib.sha256(b"".join(self.obs[c + "_image"].tobytes() for c in CAMERAS)).hexdigest()
                           if render else None)
        self.arrays = {k: [] for k in ("action", "state", "physics", "phase", "color", "geometry")}
        self.images = {c: [] for c in CAMERAS}
        self.writer = (imageio.get_writer(output / f"{self.name}.mp4", fps=self.fps,
                                          codec="libx264", quality=7) if render else None)
        self.events = []
        self.phase, self.color = "settle", "none"
        self.train_end = 0
        self.image_file = None
        if render and stream_images:
            self.image_file = h5py.File(output / f"{self.name}.hdf5", "x")
            for cam in CAMERAS:
                shape = self.obs[cam + "_image"].shape
                self.image_file.create_dataset(f"obs/{cam}_image", shape=(0, *shape),
                    maxshape=(None, *shape),
                    chunks=((stream_batch_frames, min(32, shape[0]), min(32, shape[1]), 3)
                            if stream_batch_frames > 1 else (1, *shape)), dtype="uint8",
                    compression="gzip", compression_opts=stream_compression)

    def flush_images(self):
        if self.image_file is None:
            return
        for cam, frames in self.pending_images.items():
            if frames:
                ds = self.image_file[f"obs/{cam}_image"]
                begin = len(ds)
                ds.resize(begin + len(frames), axis=0)
                ds[begin:] = np.asarray(frames)
                frames.clear()

    def pos(self, name):
        return self.env.sim.data.body_xpos[self.env.body_ids[name]].copy()

    def rot(self, name):
        return self.env.sim.data.body_xmat[self.env.body_ids[name]].reshape(3, 3).copy()

    def grasp_rotation(self, name):
        zone = getattr(self.env, 'spawn_layout', {}).get(name, {}).get('zone_id')
        angle = np.deg2rad(self.grasp_yaw_degrees if zone in self.grasp_yaw_zones else 0.)
        yaw = np.array([[np.cos(angle), -np.sin(angle), 0.],
                        [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
        return self.rot(name) @ yaw @ DOWN

    def step(self, action):
        if not np.isfinite(action).all() or np.max(np.abs(action)) > 1:
            raise DemoFailure("invalid_action")
        self.arrays["state"].append(state_vector(self.obs))
        self.arrays["physics"].append(self.env.sim.get_state().flatten().copy())
        if self.render:
            frames = []
            for cam in CAMERAS:
                rgb = self.obs[cam + "_image"][::-1].copy()
                if self.image_file is None:
                    self.images[cam].append(rgb)
                else:
                    self.pending_images[cam].append(rgb)
                frames.append(rgb)
            if len(self.pending_images[CAMERAS[0]]) >= self.stream_batch_frames:
                self.flush_images()
            self.writer.append_data(np.concatenate(frames, axis=1))
        self.arrays["action"].append(action)
        self.arrays["phase"].append(self.phase)
        self.arrays["color"].append(self.color)
        self.obs, _, _, _ = self.env.step(action)
        geo = self.env.geometry()
        geo["eef_xyz"] = self.obs["robot0_eef_pos"].tolist()
        self.arrays["geometry"].append(geo)
        if not np.isfinite(self.env.sim.get_state().flatten()).all():
            raise DemoFailure("nonfinite_physics")

    def placement_rotation(self, name, eef_rotation):
        rotation = self.rot(name).T @ eef_rotation
        zone = getattr(self.env, 'spawn_layout', {}).get(name, {}).get('zone_id')
        if self.task == 'slot' and zone in self.grasp_yaw_zones and self.slot_placement_yaw_degrees:
            # Square blocks may be placed at90deg without changing their footprint.
            # Physically rotate the held block/gripper in the air so opening the
            # fingers will not push an already placed neighbour out of its slot.
            angle = np.deg2rad(self.slot_placement_yaw_degrees)
            yaw = np.array([[np.cos(angle), -np.sin(angle), 0.],
                            [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
            rotation = yaw @ rotation
        return rotation

    def move(self, phase, target, rotation, grip, max_steps=110, min_steps=12, tolerance=.0025):
        self.phase = phase
        target = np.array(target, dtype=float)
        consecutive = 0
        for i in range(max_steps):
            self.step(control(self.env, target, rotation, grip))
            c = self.env.robots[0].controller
            error = np.linalg.norm(c.ee_pos - target)
            angle = np.linalg.norm(T.quat2axisangle(T.mat2quat(rotation @ c.ee_ori_mat.T)))
            consecutive = consecutive + 1 if error < tolerance and angle < .035 else 0
            if i >= min_steps and consecutive >= max(1, round(5*self.fps/20)):
                return
        raise DemoFailure(f"{phase}_tracking_error_{error * 1000:.1f}mm_{np.rad2deg(angle):.1f}deg")

    def hold(self, phase, target, rotation, grip, steps):
        self.phase = phase
        for _ in range(steps):
            self.step(control(self.env, np.array(target), rotation, grip))

    def run(self, block_limit=None):
        ztable = self.env.cfg["table_z"]
        # Settle with the actual reset pose before choosing object coordinates.
        self.phase = "settle"
        for _ in range(20):
            self.step(np.array([0, 0, 0, 0, 0, 0, -1.], dtype=np.float32))
        for index, name in enumerate(self.env.order):
            self.color = name
            source = self.pos(name)
            rotation = self.grasp_rotation(name)
            current = self.obs["robot0_eef_pos"]
            self.move("clearance", np.r_[current[:2], ztable + .24], rotation, -1.)
            self.move("approach", np.r_[source[:2], ztable + .18], rotation, -1.)
            grasp = source + [0, 0, .005]
            self.move("descend_grasp", grasp, rotation, -1., tolerance=.003)
            self.hold("close", grasp, rotation, 1., 25)
            self.move("lift", np.r_[source[:2], ztable + .22], rotation, 1.)
            if self.pos(name)[2] < ztable + .07 or not self.env._check_grasp(
                    self.env.robots[0].gripper, self.env.blocks[name]):
                raise DemoFailure("grasp_or_lift_failed")
            self.events.append(dict(color=name, event="lift", frame=len(self.arrays["action"])))
            if index == 0:
                self.prefix_end = len(self.arrays["action"])
            # Align the held block's axes with the table axes before placement.
            c = self.env.robots[0].controller
            place_rotation = self.placement_rotation(name, c.ee_ori_mat)
            self.move("align", np.r_[self.obs["robot0_eef_pos"][:2], ztable + .22], place_rotation, 1.)
            offset = self.obs["robot0_eef_pos"] - self.pos(name)
            if self.task == "slot":
                destination = np.r_[self.env.slot_by_color[name], ztable + self.env.half[2]]
            elif index == 0:
                destination = np.r_[self.env.center, ztable + self.env.half[2]]
            else:
                destination = self.pos(self.env.order[index - 1]) + [0, 0, 2 * self.env.half[2]]
            hover = destination + offset
            hover[2] = ztable + .22
            self.move("transport", hover, place_rotation, 1.)
            clearance = self.stack_release_clearance if self.task == 'stack' else .001
            place = destination + offset + [0, 0, clearance]
            self.move("descend_place", place, place_rotation, 1., tolerance=.0035)
            self.hold("release", place, place_rotation, -1., 22)
            self.move("retreat", hover, place_rotation, -1.)
            self.hold("placement_check", hover, place_rotation, -1., 12)
            geo = self.env.geometry()
            if not all(geo[self.task + "_each"][:index + 1]):
                raise DemoFailure(f"placement_failed_{geo[self.task + '_each']}")
            self.events.append(dict(color=name, event="placed", frame=len(self.arrays["action"])))
            print(f"{self.name}: placed {name}", flush=True)
            if block_limit is not None and index + 1 >= block_limit:
                return dict(probe_blocks=index + 1)
        self.train_end = len(self.arrays["action"])
        self.hold("stability_check", hover, place_rotation, -1., 100)
        tail = self.arrays["geometry"][-100:]
        positions = np.array([[g["positions"][n] for n in self.env.order] for g in tail])
        drift = np.max(np.linalg.norm(positions - positions[0], axis=2))
        if not all(g[self.task] for g in tail) or drift > .002:
            raise DemoFailure("final_5s_stability_failed")
        retreat = min(np.linalg.norm(np.array(tail[-1]["eef_xyz"]) - p) for p in positions[-1])
        if retreat < .10:
            raise DemoFailure("insufficient_final_retreat")
        return dict(stable_seconds=5, max_block_motion_mm=float(drift * 1000), retreat_mm=float(retreat * 1000))

    def save(self, success, failure, detail):
        if self.writer:
            self.writer.close()
        arr = self.arrays
        streamed = self.image_file is not None
        if streamed:
            self.flush_images()
            self.image_file.close()
        record = dict(name=self.name, task=self.task, seed=self.seed, prompt=self.env.prompt,
                      collector_settings=dict(grasp_yaw_degrees=self.grasp_yaw_degrees,
                                              grasp_yaw_zones=list(self.grasp_yaw_zones),
                                              stack_release_clearance=self.stack_release_clearance,
                                              slot_placement_yaw_degrees=self.slot_placement_yaw_degrees),
                      order=list(self.env.order), episode_plan=self.env.episode_plan,
                      success=success, failure=failure, last_color=self.color, last_phase=self.phase,
                      fps=self.fps,
                      frames=len(arr["action"]), train_end_exclusive=self.train_end if success else 0,
                      events=self.events, final=self.env.geometry(), stability=detail,
                      initial_state_hash=self.initial_hash, initial_image_hash=self.image_hash,
                      prefix_end=getattr(self, "prefix_end", None),
                      start_zone=self.env.start_zone, target_block=self.env.target_block,
                      spawn_layout=getattr(self.env, 'spawn_layout', None),
                      video=f"{self.name}.mp4" if self.render else None,
                      file=f"{self.name}.hdf5")
        with h5py.File(self.output / record["file"], "r+" if streamed else "x") as f:
            f.attrs["record"] = json.dumps(record)
            f.attrs["model_file"] = self.env.sim.model.get_xml()
            f.attrs["config"] = json.dumps(self.env.cfg)
            for key in ("action", "state", "physics"):
                f.create_dataset(key, data=np.asarray(arr[key]), compression="gzip")
            for key in ("phase", "color"):
                f.create_dataset(key, data=np.asarray(arr[key], dtype="S32"))
            f.create_dataset("initial_physics", data=self.initial)
            f.create_dataset("final_physics", data=self.env.sim.get_state().flatten())
            # Use a dataset, not a large HDF5 attribute, for per-step diagnostics.
            f.create_dataset("geometry_json", data=json.dumps(arr["geometry"]))
            if self.render:
                for cam in CAMERAS:
                    if streamed:
                        if len(f[f"obs/{cam}_image"]) != len(arr["action"]):
                            raise RuntimeError("Streamed image/action count mismatch")
                    else:
                        f.create_dataset(f"obs/{cam}_image", data=np.asarray(self.images[cam]), compression="gzip")
        (self.output / f"{self.name}.json").write_text(json.dumps(record, indent=2))
        return record


def write_page(output, records):
    sections = []
    for r in records:
        result = "성공" if r["success"] else "실패: " + html.escape(r["failure"] or "unknown")
        video = f'<video controls preload="none" src="{r["video"]}"></video>' if r["video"] else "물리 검사 — 영상 없음"
        sections.append(f'<section><h2>{html.escape(r["name"])} · {r["task"]} · {result}</h2>{video}</section>')
    (output / "index.html").write_text('''<!doctype html><meta charset="utf-8"><title>5블록 자동 수집</title>
<style>body{background:#15202b;color:#eee;font:17px sans-serif;margin:24px}video{width:100%;max-width:1024px}
section{margin-bottom:28px}</style><h1>Task 1 슬롯 배치 / Task 2 중앙 적층 — 자동 시연</h1>
<p>학습 모델이 아닌 위치 기반 수집기입니다. 외부 / 손목 카메라. 5개 배치 후 5초 유지해야 성공입니다.
실패도 모두 표시합니다. 마지막 5초 안정성 검사는 학습 구간에서 제외합니다.</p>''' + "".join(sections))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--tasks", choices=("slot", "stack"), nargs="+", default=["slot", "stack"])
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--physics-only", action="store_true")
    parser.add_argument("--start-zone", help="Force the target block into this grid Zone ID")
    parser.add_argument("--target-block", help="Colour assigned to --start-zone (default: red)")
    args = parser.parse_args()
    if json.loads(args.config.read_text()).get('show_zone_overlay', False):
        parser.error('Disable show_zone_overlay for demonstration collection; use the grid preview for debugging')
    args.output.mkdir(parents=True, exist_ok=False)
    cfgpath = args.output / "scene_config.json"
    cfgpath.write_text(args.config.read_text())
    files = [Path(__file__), Path(__file__).with_name("five_block_goal_pair.py"),
             Path(__file__).with_name("collect_custom_goal_pair.py"),
             Path(__file__).with_name("grid_zones.py"), Path(__file__).with_name("grid_zone_overlay.py"), cfgpath]
    protocol = dict(generator="scripted physics-only expert; no learned model; no MimicGen augmentation",
                    fps=20, cameras=CAMERAS, image_size=args.image_size, image_transform="vertical flip",
                    state="eef xyz + axisangle + two gripper joints", action="relative OSC pose6 + gripper; +1 close",
                    seeds=args.seeds, tasks=args.tasks, physics_only=args.physics_only,
                    acceptance="all5 ordered placements then5s stable <=2mm and final retreat>=10cm",
                    source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                    versions={n: version(n) for n in ("robosuite", "mujoco", "h5py")})
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    records = []
    for seed in args.seeds:
        for task in args.tasks:
            env = make_env(task, seed, args.image_size, not args.physics_only, cfgpath, cameras=CAMERAS,
                           start_zone=args.start_zone, target_block=args.target_block)
            try:
                collector = Collector(env, task, seed, args.output, not args.physics_only)
                if hasattr(env, 'zone_report'):
                    (args.output / 'grid_report.json').write_text(json.dumps(env.zone_report, indent=2))
                success, failure, detail = False, None, {}
                try:
                    detail = collector.run()
                    success = True
                except DemoFailure as error:
                    failure = str(error)
                record = collector.save(success, failure, detail)
                records.append(record)
                print(json.dumps({k: record[k] for k in ("name", "success", "failure", "frames")}), flush=True)
                (args.output / "summary.json").write_text(json.dumps(records, indent=2))
                # Physics-only checks never produce candidate image-training demos.
                (args.output / "accepted.json").write_text(json.dumps(
                    [r["file"] for r in records if r["success"] and not args.physics_only], indent=2))
                write_page(args.output, records)
            finally:
                env.close()
    (args.output / "COMPLETE").write_text("collection finished; see summary.json for failures\n")


if __name__ == "__main__":
    main()
