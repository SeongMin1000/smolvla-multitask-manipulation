"""Check the exact LIBERO-90 pair with native demonstration action replay."""

import json
import os

os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.abspath("var/libero/setup_check/config"))
os.environ.setdefault("MUJOCO_GL", "egl")


def main():
    import h5py
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image
    from robosuite.utils.transform_utils import quat2axisangle
    from lerobot.envs.libero import LiberoEnv, _get_suite
    from lerobot.grad_project.training.libero_pair_data import ROOT, load_manifest

    manifest = load_manifest()
    suite = _get_suite("libero_90")
    results = []
    html = []
    for task in manifest["tasks"]:
        env = LiberoEnv(suite, task["id"], "libero_90", obs_type="pixels_agent_pos",
                        observation_width=128, observation_height=128)
        try:
            for demo_id in (0, 24, 49):
                env.reset(seed=0)
                with h5py.File(task["raw_file"], "r") as source:
                    demo = source[f"data/demo_{demo_id}"]
                    raw = env._env.set_init_state(demo["states"][0])
                    state = np.concatenate([raw["robot0_eef_pos"], quat2axisangle(raw["robot0_eef_quat"]), raw["robot0_gripper_qpos"]])
                    reference = np.concatenate([demo["obs/ee_states"][0], demo["obs/gripper_states"][0]])
                    camera_mae = {}
                    for recorded, simulated in (("agentview_rgb", "agentview_image"), ("eye_in_hand_rgb", "robot0_eye_in_hand_image")):
                        real = demo[f"obs/{recorded}"][0]
                        generated = raw[simulated]
                        camera_mae[recorded] = {
                            "raw": float(np.abs(real.astype(float) - generated).mean()),
                            "rotate180": float(np.abs(real.astype(float) - generated[::-1, ::-1]).mean()),
                            "vertical_flip": float(np.abs(real.astype(float) - generated[::-1]).mean()),
                            "horizontal_flip": float(np.abs(real.astype(float) - generated[:, ::-1]).mean()),
                        }
                        Image.fromarray(np.concatenate([real[::-1, ::-1], generated[::-1, ::-1]], axis=1)).save(
                            ROOT / "preview" / f'{task["key"]}_demo{demo_id}_{recorded}_comparison.png')
                    actions = demo["actions"][:]
                    record_frames = np.concatenate([demo["obs/agentview_rgb"][:][:, ::-1, ::-1],
                                                     demo["obs/eye_in_hand_rgb"][:][:, ::-1, ::-1]], axis=2)
                frames = []
                successes = []
                for index, action in enumerate(actions):
                    # Direct native environment stepping: no state forcing after initialization.
                    raw, _, _, _ = env._env.step(action)
                    success = bool(env._env.check_success())
                    successes.append(success)
                    sim = np.concatenate([raw["agentview_image"][::-1, ::-1], raw["robot0_eye_in_hand_image"][::-1, ::-1]], axis=1)
                    frames.append(np.concatenate([record_frames[index], sim], axis=0))
                filename = f'{task["key"]}_demo{demo_id}_replay.mp4'
                imageio.mimsave(ROOT / "preview" / filename, frames, fps=20)
                item = {"task": task["key"], "demo": demo_id, "steps": len(actions),
                        "initial_state_max_abs_error": float(np.max(np.abs(state - reference))),
                        "camera_mae_by_transform": camera_mae, "success_any": any(successes),
                        "success_final": successes[-1], "video": filename}
                results.append(item)
                print(json.dumps(item), flush=True)
                html.append(f'<h2>{task["key"]} / demo {demo_id} — native action replay</h2>'
                            f'<video controls width="768" src="{filename}"></video>')
        finally:
            env.close()
    (ROOT / "replay_report.json").write_text(json.dumps(results, indent=2))
    page = ROOT / "preview/index.html"
    marker = "<!-- replay -->"
    page.write_text(page.read_text().split(marker)[0] + marker +
                    '<h1>시연 액션 재생 검사</h1><p>위쪽 원본 시연 / 아래쪽 시뮬레이션. 학습 모델 실행 아님.</p>' + "".join(html))


if __name__ == "__main__":
    main()
