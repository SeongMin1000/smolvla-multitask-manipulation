"""Replay saved rollout commands to inspect grasp and goal geometry, without policy changes."""

import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", str(Path("var/libero/setup_check/config").resolve()))


def main():
    import imageio.v2 as iio
    import numpy as np
    from PIL import Image, ImageDraw

    from lerobot.envs.libero import LiberoEnv, _get_suite

    root = Path("var/libero90_pair/baseline_seed20261116")
    out = root / "A_regression_analysis"
    out.mkdir(exist_ok=True)
    summaries = []
    names = ("akita_black_bowl_2", "plate_1", "akita_black_bowl_3")
    for stage, folder in (("middle", "joint_mid_eval"), ("final", "joint_eval")):
        env = LiberoEnv(_get_suite("libero_90"), 14, "libero_90", obs_type="pixels_agent_pos",
                        observation_width=128, observation_height=128, episode_length=400)
        try:
            for init in (1, 4, 8, 9):
                records = json.loads((root / folder / f"A_init{init:02d}.json").read_text())
                video = iio.mimread(root / folder / f"A_init{init:02d}.mp4")
                env.init_state_id = init
                env.reset(seed=20261116 + init)
                native = env._env.env
                robot = native.robots[0]

                def snapshot():
                    pos = {n: native.sim.data.body_xpos[native.obj_body_id[n]].copy() for n in names}
                    grasp = native._check_grasp(robot.gripper, native.objects_dict[names[0]])
                    return {"positions": {n: p.tolist() for n, p in pos.items()},
                            "grasp_contact": bool(grasp),
                            "eef": native.sim.data.get_site_xpos(robot.gripper.important_sites["grip_site"]).tolist(),
                            "plate_xy_m": float(np.linalg.norm((pos[names[0]] - pos[names[1]])[:2])),
                            "back_bowl_xy_m": float(np.linalg.norm((pos[names[0]] - pos[names[2]])[:2]))}

                initial = snapshot()
                trajectory = []
                image_mae = []
                mismatches = []
                for index, saved in enumerate(records):
                    # Use the identical underlying step, but inspect before LiberoEnv auto-reset on success.
                    raw, _, _, _ = env._env.step(np.asarray(saved["action"], dtype=np.float32))
                    row = snapshot()
                    row.update(step=index, time_s=(index + 1) / 20,
                               gripper_action=saved["action"][-1],
                               success=bool(env._env.check_success()),
                               wrong_goal=bool(native._eval_predicate(["on", names[0], names[2]])))
                    if row["success"] != saved["success"]:
                        mismatches.append(index)
                    if index % 20 == 0:
                        rendered = np.concatenate([raw["agentview_image"][::-1, ::-1],
                                                   raw["robot0_eye_in_hand_image"][::-1, ::-1]], axis=1)
                        image_mae.append(float(np.abs(rendered.astype(float) - video[index].astype(float)).mean()))
                    trajectory.append(row)
                heights = np.array([x["positions"][names[0]][2] for x in trajectory]) - initial["positions"][names[0]][2]
                contacts = [x["step"] for x in trajectory if x["grasp_contact"]]
                summary = dict(stage=stage, init=init, frames=len(records), success=trajectory[-1]["success"],
                               success_trace_mismatches=mismatches, sampled_video_mae=float(np.mean(image_mae)),
                               max_height_gain_mm=float(heights.max() * 1000),
                               grasp_contact_frames=len(contacts), first_grasp_step=contacts[0] if contacts else None,
                               first_lift_20mm_step=int(np.flatnonzero(heights > .02)[0]) if (heights > .02).any() else None,
                               min_plate_xy_mm=min(x["plate_xy_m"] for x in trajectory) * 1000,
                               final_plate_xy_mm=trajectory[-1]["plate_xy_m"] * 1000,
                               min_back_bowl_xy_mm=min(x["back_bowl_xy_m"] for x in trajectory) * 1000,
                               wrong_goal_any=any(x["wrong_goal"] for x in trajectory))
                (out / f"{stage}_init{init:02d}_geometry.json").write_text(json.dumps({"initial": initial, "trajectory": trajectory, "summary": summary}, indent=2))
                summaries.append(summary)
                print(json.dumps(summary), flush=True)
        finally:
            env.close()
    (out / "summary.json").write_text(json.dumps(summaries, indent=2))
    for init in (1, 4, 8, 9):
        mid = iio.mimread(root / "joint_mid_eval" / f"A_init{init:02d}.mp4")
        final = iio.mimread(root / "joint_eval" / f"A_init{init:02d}.mp4")
        with iio.get_writer(out / f"init{init:02d}_comparison.mp4", fps=20) as writer:
            for t in range(max(len(mid), len(final))):
                canvas = Image.new("RGB", (1024, 320), (20, 20, 20))
                draw = ImageDraw.Draw(canvas)
                for x, frames, label in ((0, mid, "2500 steps"), (512, final, "5000 steps")):
                    canvas.paste(Image.fromarray(frames[min(t, len(frames) - 1)]).resize((512, 256)), (x, 50))
                    suffix = " | END (last frame held)" if t >= len(frames) else ""
                    draw.text((x + 10, 15), f"{label} | init {init} | {(t+1)/20:.2f}s{suffix}", fill="white")
                writer.append_data(np.asarray(canvas))
    page = '<!doctype html><meta charset="utf-8"><title>A regression comparison</title><style>body{background:#182027;color:#eee;font:18px sans-serif;margin:30px}video{width:100%;max-width:1100px}a{color:#8cf}</style><h1>A: 중간 성공 → 최종 실패</h1><p>왼쪽: 공동 2,500스텝 / 오른쪽: 공동 5,000스텝. 각 영상은 외부·손목 화면입니다. 성공으로 종료된 영상은 마지막 프레임을 유지합니다.</p>'
    for init in (1, 4, 8, 9):
        page += f'<h2>초기 배치 {init}</h2><video controls src="init{init:02d}_comparison.mp4"></video>'
    page += '<p><a href="summary.json">물체 위치·접촉·재생 검증 수치</a></p>'
    (out / "index.html").write_text(page)


if __name__ == "__main__":
    main()
