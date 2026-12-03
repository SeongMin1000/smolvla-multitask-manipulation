"""Create small paired scripted demonstrations; no learned policy or MimicGen augmentation.

Records pre-action observations aligned with actions, simulator states, geometry,
phase labels, and videos. Failed attempts remain in the audit HDF5; an explicit
success mask is the only candidate training subset. No training runs here.
"""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
from robosuite.utils import transform_utils as T

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.simulation.custom_goal_pair import CAMERAS, PROMPTS, make_env


def state_vector(obs):
    return np.r_[obs["robot0_eef_pos"], T.quat2axisangle(obs["robot0_eef_quat"]),
                 obs["robot0_gripper_qpos"]].astype(np.float32)


def control(env, target, rotation, grip):
    controller = env.robots[0].controller
    # OSC_POSE normalized relative actions. Physics/controller execute all movement.
    delta = T.quat2axisangle(T.mat2quat(rotation @ controller.ee_ori_mat.T))
    return np.r_[np.clip((target - controller.ee_pos) / 0.05 * 0.6, -0.35, 0.35),
                 np.clip(delta / 0.5 * 0.6, -0.35, 0.35), grip].astype(np.float32)


def collect(task, seed, out, image_size):
    env = make_env(task, seed, image_size)
    rows, actions, states, physics, phases = [], [], [], [], []
    images = {c: [] for c in CAMERAS}
    name = f"{task}_{seed:03d}"
    writer = imageio.get_writer(out / f"{name}.mp4", fps=20, codec="libx264", quality=7)
    try:
        obs = env.reset()
        initial = env.sim.get_state().flatten().copy()
        xml = env.sim.model.get_xml()
        image_hash = hashlib.sha256(b"".join(obs[c + "_image"].tobytes() for c in CAMERAS)).hexdigest()
        source = env.sim.data.body_xpos[env.cubeA_body_id].copy()
        rotation = np.diag([-1., 1., -1.])
        destination = env.slot_xy if task == "slot" else env.stack_xy
        release_z = 0.812 if task == "slot" else 0.832
        # Identical initial phases for the paired tasks. Only transport onward differs.
        waypoints = [
            ("approach", np.r_[source[:2], 0.96], -1., 65),
            ("descend_grasp", np.r_[source[:2], 0.815], -1., 55),
            ("close", np.r_[source[:2], 0.815], 1., 25),
            ("lift", np.r_[source[:2], 0.98], 1., 55),
            ("transport", np.r_[destination, 0.98], 1., 65),
            ("descend_place", np.r_[destination, release_z], 1., 55),
            ("release", np.r_[destination, release_z], -1., 20),
            ("retreat", np.r_[destination, 1.06], -1., 40),
            ("verify", np.r_[destination, 1.06], -1., 40),
        ]
        for phase, target, grip, steps in waypoints:
            for _ in range(steps):
                action = control(env, target, rotation, grip)
                states.append(state_vector(obs))
                physics.append(env.sim.get_state().flatten().copy())
                frame = []
                for camera in CAMERAS:
                    # Native robosuite OpenGL rendering has bottom-up rows.
                    rgb = obs[camera + "_image"][::-1].copy()
                    images[camera].append(rgb)
                    frame.append(rgb)
                writer.append_data(np.concatenate(frame, axis=1))
                actions.append(action)
                phases.append(phase)
                obs, _, _, _ = env.step(action)
                metrics = env.geometry()
                metrics["eef_xyz"] = obs["robot0_eef_pos"].tolist()
                rows.append(metrics)
        # Require support, release, footprint and two seconds of low motion at the end.
        tail = rows[-40:]
        red = np.array([x["red_xyz"] for x in tail])
        stable = np.max(np.linalg.norm(red - red[0], axis=1)) < 0.002
        success = bool(stable and all(x[task] for x in tail)
                       and np.linalg.norm(np.array(tail[-1]["eef_xyz"]) - red[-1]) > 0.10)
        record = dict(name=name, task=task, prompt=PROMPTS[task], seed=seed,
                      success=success, stable_last_2s=bool(stable),
                      final=rows[-1], steps=len(actions), video=f"{name}.mp4",
                      initial_state_hash=hashlib.sha256(initial.tobytes()).hexdigest(),
                      initial_image_hash=image_hash)
        return record, dict(actions=np.array(actions), states=np.array(states),
                            physics=np.array(physics), images=images, phases=phases,
                            geometry=rows, initial=initial, xml=xml,
                            final_physics=env.sim.get_state().flatten().copy())
    finally:
        writer.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=lerobot_root() / "var/custom_goal_pair/pilot_v1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--image-size", type=int, default=256)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(status="pilot", generator="scripted OSC feedback, not learned policy or MimicGen",
                    tasks=PROMPTS, seeds=args.seeds, control_hz=20, image_size=args.image_size,
                    image_transform="vertical flip only", action="relative OSC_POSE 6 + gripper; +1 close",
                    state="eef xyz + axisangle + gripper joint positions (8)",
                    red_block_m=[.04, .04, .02], support_block_m=[.05, .05, .02],
                    target_area_m=[.10, .20], slot_xy=[.08, -.065], stack_xy=[.08, .0],
                    success="full footprint/support/no gripper contact/2s stability/retreated >10cm",
                    versions={n: version(n) for n in ("robosuite", "mujoco", "h5py")})
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    records = []
    with h5py.File(args.output / "attempts.hdf5", "x") as f:
        f.attrs["protocol"] = json.dumps(protocol)
        data = f.create_group("data")
        for seed in args.seeds:
            prefix = None
            for task in PROMPTS:
                record, arrays = collect(task, seed, args.output, args.image_size)
                records.append(record)
                group = data.create_group(record["name"])
                group.attrs["record"] = json.dumps(record)
                group.attrs["model_file"] = arrays["xml"]
                for key in ("actions", "states", "physics", "initial", "final_physics"):
                    group.create_dataset(key, data=arrays[key], compression="gzip")
                group.create_dataset("phase", data=np.array(arrays["phases"], dtype="S32"))
                group.attrs["geometry"] = json.dumps(arrays["geometry"])
                for camera, pixels in arrays["images"].items():
                    group.create_dataset(f"obs/{camera}_image", data=np.array(pixels), compression="gzip")
                if prefix is None:
                    prefix = (record, arrays["actions"][:200].copy(), arrays["physics"][:200].copy())
                else:
                    assert record["initial_state_hash"] == prefix[0]["initial_state_hash"]
                    assert record["initial_image_hash"] == prefix[0]["initial_image_hash"]
                    np.testing.assert_array_equal(arrays["actions"][:200], prefix[1])
                    np.testing.assert_array_equal(arrays["physics"][:200], prefix[2])
                f.flush()
                (args.output / "summary.json").write_text(json.dumps(records, indent=2))
                print(json.dumps(record), flush=True)
        f.create_dataset("mask/success", data=np.array([r["name"] for r in records if r["success"]], dtype="S32"))
    sections = []
    for seed in args.seeds:
        sections.append(f"<h2>배치 {seed}</h2><div class='pair'>")
        for r in records:
            if r["seed"] == seed:
                sections.append(f"<section><h3>{r['task']} — {'성공' if r['success'] else '실패'}</h3>"
                                f"<video controls muted loop src='{r['video']}'></video></section>")
        sections.append("</div>")
    (args.output / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Custom goal pair pilot</title>"
        "<style>body{background:#17212b;color:#eee;font:17px sans-serif;margin:24px}"
        ".pair{display:flex;gap:16px}section{width:50%}video{width:100%}</style>"
        "<h1>슬롯 놓기 / 중앙 적층 — 환경·시연 생성 검증</h1>"
        "<p>학습 모델이 아닌 위치 기반 시연입니다. 각 영상 왼쪽 외부 / 오른쪽 손목 카메라. "
        "두 작업은 같은 초기 배치와 파지·들기 동작을 사용합니다. 현재는 빨강 블록 하나를 옮기는 파일럿입니다.</p>"
        "<p>빨강 4×4×2cm / 초록 받침 5×5×2cm. 20×10cm 목표 구역 내 슬롯과 적층 위치가 모두 보입니다. "
        "놓은 뒤 손을 뗀 상태로 2초간 유지하고 집게가 10cm 이상 떨어져야 성공입니다.</p>"
        + "".join(sections))


if __name__ == "__main__":
    main()
