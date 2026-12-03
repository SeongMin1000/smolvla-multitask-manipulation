"""Check the installed LIBERO goal pair; does not evaluate a learned policy."""

import argparse
import importlib.util
import json
import os
from importlib.metadata import version
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("var/libero/setup_check"))
    parser.add_argument("--assets", type=Path, default=Path.home() / ".cache/libero/assets")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    assets = args.assets.resolve()
    if not (assets / "scenes/libero_tabletop_base_style.xml").is_file():
        raise FileNotFoundError(f"Download lerobot/libero-assets first: {assets}")

    import yaml

    spec = importlib.util.find_spec("libero")
    root = Path(spec.origin).parent / "libero"
    config_dir = out / "config"
    config_dir.mkdir(exist_ok=True)
    config = {
        "assets": str(assets),
        "benchmark_root": str(root),
        "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"),
        "datasets": str(out.parent / "public_dataset"),
    }
    (config_dir / "config.yaml").write_text(yaml.safe_dump(config))
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    os.environ.setdefault("MUJOCO_GL", "egl")

    import imageio.v2 as imageio
    import numpy as np
    import torch
    from PIL import Image

    from lerobot.envs.libero import LiberoEnv, _get_suite

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this process")
    assert float(torch.ones(4, device="cuda").sum()) == 4.0
    suite = _get_suite("libero_goal")
    selected = {"put_the_bowl_on_the_plate", "put_the_bowl_on_the_stove"}
    report = {
        "purpose": "Environment integration only; no learned policy, no grasp/success evaluation",
        "gpu": torch.cuda.get_device_name(0),
        "versions": {k: version(k) for k in ("hf-libero", "mujoco", "robosuite", "torch")},
        "config": config,
        "tasks": [],
    }
    for task_id, task in enumerate(suite.tasks):
        if task.name not in selected:
            continue
        print(f"CHECK {task_id}: {task.name}", flush=True)
        env = LiberoEnv(
            suite, task_id, "libero_goal", obs_type="pixels_agent_pos",
            observation_width=256, observation_height=256, control_mode="relative",
        )
        item = {"id": task_id, "name": task.name, "language": task.language, "resets": []}
        try:
            for reset_index in range(2):
                obs, _ = env.reset(seed=reset_index)
                start = obs["robot_state"]["eef"]["pos"].copy()
                frames = []
                camera_checks = {}

                def capture(observation):
                    views = []
                    for name, raw in observation["pixels"].items():
                        assert raw.shape == (256, 256, 3) and raw.dtype == np.uint8
                        assert np.isfinite(raw).all() and raw.std() > 1
                        camera_checks[name] = {"shape": list(raw.shape), "std": float(raw.std())}
                        # Match LeRobot LiberoEnv.render's display orientation.
                        views.append(raw[::-1, ::-1].copy())
                    return np.concatenate(views, axis=1)

                initial_image = capture(obs)
                Image.fromarray(initial_image).save(out / f"{task.name}_init{reset_index}.png")
                frames.append(initial_image)
                displacement = []
                for step in range(40):
                    action = np.zeros(7, dtype=np.float32)
                    action[2] = 0.1 if step < 20 else -0.1
                    action[-1] = -1
                    obs, reward, terminated, truncated, info = env.step(action)
                    pos = obs["robot_state"]["eef"]["pos"]
                    assert np.isfinite(pos).all()
                    displacement.append(float(np.linalg.norm(pos - start)))
                    frames.append(capture(obs))
                    if terminated or truncated:
                        break
                assert max(displacement) > 0.001, "Command did not move the end effector"
                assert not np.array_equal(frames[0], frames[-1]), "Camera did not change"
                video_name = f"{task.name}_init{reset_index}.mp4"
                imageio.mimsave(out / video_name, frames, fps=20)
                item["resets"].append({
                    "init_state_index": reset_index, "steps": len(displacement),
                    "max_eef_displacement_m": max(displacement), "cameras": camera_checks,
                    "video": video_name,
                })
        finally:
            env.close()
        report["tasks"].append(item)
    assert len(report["tasks"]) == 2
    report["status"] = "passed"
    (out / "report.json").write_text(json.dumps(report, indent=2))
    sections = []
    for item in report["tasks"]:
        for reset in item["resets"]:
            sections.append(f'<h2>{item["language"]} / init {reset["init_state_index"]}</h2>'
                            f'<video controls loop width="768" src="{reset["video"]}"></video>')
    (out / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>LIBERO setup check</title>'
        '<style>body{background:#182027;color:#eee;font-family:sans-serif;margin:30px}'
        'video{max-width:100%}</style><h1>LIBERO 환경 실행 검사</h1>'
        '<p>왼쪽 외부 카메라 / 오른쪽 손목 카메라. 단순 위·아래 이동 검사이며 모델 실행이 아닙니다.</p>'
        + "".join(sections)
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
