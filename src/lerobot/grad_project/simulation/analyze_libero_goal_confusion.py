"""Audit public-rollout goal direction and paired local learning curves.

Replays recorded commands, checks replay against saved video and success traces,
then measures all object positions. No new policy inference or retraining.
"""

import json
import math
import os
import argparse
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", str(Path("var/libero/setup_check/config").resolve()))
PUBLIC = Path("var/libero90_pair/public_reference/alexsuw_seen100k/pair_eval_400_20261117")
LOCAL = Path("var/libero90_pair/long_baseline_seed20261116")
OUT = PUBLIC / "goal_analysis"
MOVING = "akita_black_bowl_2"
PLATE = "plate_1"
BACK = "akita_black_bowl_3"
FRONT = "akita_black_bowl_1"


def report():
    """Summarize replay geometry; keep observational labels separate from causes."""
    import numpy as np

    summaries = json.loads((OUT / "summary.json").read_text())
    comparisons = paired_comparison()
    (OUT / "paired_learning_curve.json").write_text(json.dumps(comparisons, indent=2))
    labels = {
        ("A", 2): "접시까지 운반했으나 중심에서 어긋나 배치 실패",
        ("A", 4): "접시까지 운반했으나 중심에서 어긋나 배치 실패",
        ("A", 7): "집기를 시도했으나 목표 그릇을 들어 운반하지 못함",
        ("A", 8): "집기를 시도했으나 목표 그릇을 들어 운반하지 못함",
        ("B", 0): "뒤쪽 그릇까지 운반했으나 적층 실패",
        ("B", 1): "뒤쪽 그릇까지 운반했으나 적층 실패",
        ("B", 6): "집기를 시도했으나 목표 그릇을 들어 운반하지 못함",
    }
    rows, cards, findings = [], [], []
    for s in summaries:
        stem = f'{s["task"]}_init{s["init"]:02d}'
        geometry = json.loads((OUT / f"{stem}_geometry.json").read_text())
        first_open = s["openings_after_lift"][:1]
        signed = None
        if first_open:
            positions = geometry["trajectory"][first_open[0]["step"]]["positions"]
            correct, other = (PLATE, BACK) if s["task"] == "A" else (BACK, PLATE)
            points = {k: np.array(v[:2]) for k, v in positions.items()}
            axis = points[other] - points[correct]
            signed = float((points[MOVING] - points[correct]) @ axis / np.linalg.norm(axis) * 1000)
        finding = {"task": s["task"], "init": s["init"], "success": s["success"],
                   "first_open_other_goal_signed_component_mm": signed,
                   "observed_failure": labels.get((s["task"], s["init"]))}
        findings.append(finding)
        if s["success"]:
            continue
        label = finding["observed_failure"]
        component = "—" if signed is None else f"{signed:+.1f}"
        rows.append(f'<tr><td><a href="#{stem}">{stem}</a></td><td>{label}</td>'
                    f'<td>{s["max_lift_mm"]:.1f}</td><td>{s["final_correct_xy_mm"]:.1f}</td>'
                    f'<td>{s["final_other_xy_mm"]:.1f}</td><td>{component}</td></tr>')
        cards.append(f'<section id="{stem}"><h2>{stem} · {label}</h2>'
                     f'<video controls preload="metadata" src="../{stem}.mp4"></video>'
                     f'<details><summary>시간별 장면 보기</summary><img loading="lazy" src="{stem}_frames.jpg"></details>'
                     f'<a href="{stem}_geometry.json">매 스텝 물체 좌표</a></section>')
    (OUT / "findings.json").write_text(json.dumps(findings, ensure_ascii=False, indent=2))
    comparison_rows = ''.join(f'<tr><td>{r["single_step"]:,} / {r["joint_step"]:,}</td><td>{r["task"]}</td>'
                              f'<td>{r["single_success"]}/10</td><td>{r["joint_success"]}/10</td></tr>' for r in comparisons)
    html = '''<!doctype html><html lang="ko"><meta charset="utf-8"><title>LIBERO 목표 혼동 검사</title>
<style>body{max-width:1100px;margin:32px auto;padding:0 20px;font:17px/1.6 sans-serif;background:#101821;color:#e4edf5}
a{color:#8bceff}table{border-collapse:collapse;width:100%}td,th{padding:10px;border:1px solid #465462;text-align:left}
video,img{max-width:100%;width:100%}section{margin:35px 0;padding:20px;background:#1d2935}small{color:#b8c9d8}</style>
<h1>공개 SmolVLA: 목표 혼동 검사</h1>
<p>A=중간 그릇을 접시에 놓기 · B=중간 그릇을 뒤쪽 그릇에 쌓기.</p>
<p>기존 20회 모델 실행에서 저장한 행동을 같은 초기 상태·시드로 재생해 물체 좌표를 추출했다.
새 모델 추론이나 시연 재생이 아니다. 전체 성공 판정의 스텝별 불일치 0회.
영상 표본 평균 절대 픽셀 차이는 각 표본 최대 3.21/255로, 압축 영상과 시각적으로도 대조했다.</p>
<p><b>실패 7회 중 3회는 집기·운반 전 실패, 4회는 올바른 목표에 접근한 뒤 배치·적층 실패.</b>
다른 작업의 목표로 바꿔 운반한 뚜렷한 사례는 확인하지 못했다. 20회 모두 다른 목표의 공식 On 판정은 발생하지 않았다.</p>
<p>단, A 실패 2회는 처음 열기 명령 시 오차 중 뒤쪽 그릇 방향 성분이 각각 +21.6mm, +10.6mm였다.
작은 방향 편향의 가능성까지 배제한 결과는 아니다. 이 성분만으로 언어 혼동이나 공동 학습의 인과 효과를 확정할 수 없다.</p>
<h2>실패별 관찰</h2><p>거리=물체 몸체 원점 사이 수평 거리. 블록/그릇 가장자리 간격이나 공식 성공 허용오차가 아니다.
방향 성분은 올바른 목표→다른 목표 방향을 +로 한 처음 열기 명령 시 오차 투영이다. 실제 손가락 접촉 해제 시점과는 다를 수 있다.</p>
<table><tr><th>실행</th><th>관찰</th><th>최대 상승 mm</th><th>최종 정답 목표 거리 mm</th><th>최종 다른 목표 거리 mm</th><th>처음 열기 방향 성분 mm</th></tr>'''
    html += ''.join(rows) + '</table><h2>전체 20회 실제 물체 XY 궤적</h2><p>초록 별=정답 목표, 빨강 별=다른 목표, 파랑 선=이동 그릇. 별은 초기 목표 위치.</p><img src="all_trajectories.png">'
    html += '''<h2>별도로 학습한 단독·공동 모델 비교</h2>
<p>공개 90-task 모델의 대조군이 아니다. 우리 단독 A/B와 공동 A+B 모델의 학습 추이를 비교했다.
같은 시작 가중치·학습 데이터·시드·정규화·작업별 샘플 노출량·평가 초기 배치를 사용한다.
단독 배치16, 공동 A8+B8이므로 총 업데이트 수와 작업별 미니배치 크기는 다르다.</p>
<table><tr><th>단독 / 공동 스텝</th><th>작업</th><th>단독 성공</th><th>공동 성공</th></tr>'''
    html += comparison_rows + '''</table><p>B가 중간에 7→3으로 감소했지만 최종은 3→5였다.
일관된 공동 학습 성능 저하가 확인된 것은 아니다. 학습 시드1개, 작업당 초기 배치10개로 제한된다.
공개 모델 자체의 인과 검증에는 공개 학습 설정에 맞춘 단독 대조군이 필요하다.</p>'''
    html += ''.join(cards) + '<p><a href="../">전체 원본 실행 영상</a> · <a href="findings.json">관찰 기록 JSON</a></p></html>'
    (OUT / "index.html").write_text(html)


def paired_comparison():
    results = []
    for single_step in (2500, 5000, 7500, 10000):
        joint_step = single_step * 2
        joint = json.loads((LOCAL / f"joint_eval_{joint_step:06d}/summary.json").read_text())["episodes"]
        for task in ("A", "B"):
            single = json.loads((LOCAL / f"{task}_eval_{single_step:06d}/summary.json").read_text())["episodes"]
            s = {r["init_state"]: r["success"] for r in single}
            j = {r["init_state"]: r["success"] for r in joint if r["task"] == task}
            assert s.keys() == j.keys()
            lost = [i for i in s if s[i] and not j[i]]
            gained = [i for i in s if not s[i] and j[i]]
            n = len(lost) + len(gained)
            p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(len(lost), len(gained)) + 1)) / 2**n)
            results.append({"task": task, "single_step": single_step, "joint_step": joint_step,
                            "samples_per_task": single_step * 16, "n": len(s),
                            "single_success": sum(s.values()), "joint_success": sum(j.values()),
                            "single_only_success_ids": lost, "joint_only_success_ids": gained,
                            "paired_exact_two_sided_p": p})
    return results


def main():
    import imageio.v2 as iio
    import numpy as np
    from PIL import Image, ImageDraw
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lerobot.envs.libero import LiberoEnv, _get_suite

    OUT.mkdir(exist_ok=False)
    episodes = json.loads((PUBLIC / "summary.json").read_text())["episodes"]
    all_summaries = []
    fig, axs = plt.subplots(4, 5, figsize=(17, 13), constrained_layout=True)
    for epi_index, epi in enumerate(episodes):
        task, init = epi["task"], epi["init_state"]
        stem = f"{task}_init{init:02d}"
        saved = json.loads((PUBLIC / f"{stem}.json").read_text())
        video = iio.mimread(PUBLIC / f"{stem}.mp4")
        env = LiberoEnv(_get_suite("libero_90"), 14 if task == "A" else 17, "libero_90",
                        obs_type="pixels_agent_pos", observation_width=256, observation_height=256,
                        episode_length=400)
        correct, other = (PLATE, BACK) if task == "A" else (BACK, PLATE)
        try:
            env.init_state_id = init
            env.reset(seed=epi["seed"])
            native = env._env.env
            robot = native.robots[0]

            def snapshot():
                pos = {n: native.sim.data.body_xpos[native.obj_body_id[n]].copy()
                       for n in (MOVING, PLATE, BACK, FRONT)}
                eef = native.sim.data.get_site_xpos(robot.gripper.important_sites["grip_site"])
                grasp = {n: bool(native._check_grasp(robot.gripper, native.objects_dict[n]))
                         for n in (MOVING, BACK, FRONT)}
                return {"positions": {k: v.tolist() for k, v in pos.items()}, "eef": eef.tolist(),
                        "grasp_contacts": grasp,
                        "correct_xy_mm": float(np.linalg.norm((pos[MOVING] - pos[correct])[:2]) * 1000),
                        "other_xy_mm": float(np.linalg.norm((pos[MOVING] - pos[other])[:2]) * 1000),
                        "correct_on": bool(native._eval_predicate(["on", MOVING, correct])),
                        "other_on": bool(native._eval_predicate(["on", MOVING, other]))}

            initial = snapshot()
            trajectory, mismatches, image_mae = [], [], []
            previous_gripper = None
            for step, command in enumerate(saved):
                action = np.asarray(command["env_action"], dtype=np.float32)
                raw, _, _, _ = env._env.step(action)
                row = snapshot()
                row.update(step=step, time_s=(step + 1) / 20, gripper=float(action[-1]),
                           success=bool(env._env.check_success()),
                           opening=bool(previous_gripper is not None and previous_gripper > 0 and action[-1] < 0))
                row["height_gain_mm"] = (row["positions"][MOVING][2] - initial["positions"][MOVING][2]) * 1000
                previous_gripper = action[-1]
                if row["success"] != command["success"]:
                    mismatches.append(step)
                if step % 20 == 0 or step == len(saved) - 1:
                    frame = np.concatenate([raw[k][::-1, ::-1] for k in
                                            ("agentview_image", "robot0_eye_in_hand_image")], axis=1)
                    image_mae.append(float(np.abs(frame.astype(float) - video[step].astype(float)).mean()))
                trajectory.append(row)

            lifted = [r for r in trajectory if r["height_gain_mm"] >= 20]
            first_lift = lifted[0]["step"] if lifted else None
            after_lift = [r for r in trajectory if first_lift is not None and r["step"] >= first_lift]
            openings = [{k: r[k] for k in ("step", "time_s", "correct_xy_mm", "other_xy_mm", "height_gain_mm")}
                        for r in after_lift if r["opening"]]
            summary = {"task": task, "init": init, "success": epi["success"],
                       "success_trace_mismatches": mismatches, "video_sample_mae": float(np.mean(image_mae)),
                       "video_sample_max_mae": float(np.max(image_mae)),
                       "other_goal_on_any": any(r["other_on"] for r in trajectory),
                       "max_lift_mm": max(r["height_gain_mm"] for r in trajectory),
                       "first_lift_step": first_lift,
                       "min_correct_xy_after_lift_mm": min((r["correct_xy_mm"] for r in after_lift), default=None),
                       "min_other_xy_after_lift_mm": min((r["other_xy_mm"] for r in after_lift), default=None),
                       "final_correct_xy_mm": trajectory[-1]["correct_xy_mm"],
                       "final_other_xy_mm": trajectory[-1]["other_xy_mm"], "openings_after_lift": openings,
                       "max_object_height_gains_mm": {
                           n: max((r["positions"][n][2] - initial["positions"][n][2]) * 1000 for r in trajectory)
                           for n in (MOVING, BACK, FRONT)}}
            (OUT / f"{stem}_geometry.json").write_text(json.dumps({"initial": initial,
                     "trajectory": trajectory, "summary": summary}, indent=2))
            all_summaries.append(summary)
            (OUT / "summary.json").write_text(json.dumps(all_summaries, indent=2))
            print(json.dumps(summary), flush=True)

            ax = axs.flat[epi_index]
            points = np.array([r["positions"][MOVING][:2] for r in trajectory]) * 100
            ax.plot(points[:, 0], points[:, 1], color="#176eb0", lw=1)
            ax.scatter(points[0, 0], points[0, 1], c="black", marker="x", label="start")
            ax.scatter(points[-1, 0], points[-1, 1], c="purple", marker="x", label="end")
            for n, color, label in ((correct, "green", "correct"), (other, "red", "other")):
                xy = np.array(initial["positions"][n][:2]) * 100
                ax.scatter(*xy, c=color, marker="*", s=100, label=label)
            ax.set_title(f'{stem}: {"success" if epi["success"] else "FAIL"}')
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(alpha=.2)
            ax.set_xlabel("world X (cm)")
            ax.set_ylabel("world Y (cm)")
            if epi_index == 0:
                ax.legend(fontsize=7)
            if not epi["success"]:
                selected = sorted(set([0, 39, 79, 119, 159, 199, 299, len(video)-1]))
                canvas = Image.new("RGB", (1024, 4 * 286), (24, 30, 34))
                draw = ImageDraw.Draw(canvas)
                for j, index in enumerate(selected):
                    x, y = (j % 2) * 512, (j // 2) * 286
                    canvas.paste(Image.fromarray(video[index]), (x, y + 30))
                    row = trajectory[index]
                    draw.text((x+5, y+8), f'{stem} t={row["time_s"]:.2f}s correct={row["correct_xy_mm"]:.0f}mm other={row["other_xy_mm"]:.0f}mm', fill="white")
                canvas.save(OUT / f"{stem}_frames.jpg")
        finally:
            env.close()
    fig.savefig(OUT / "all_trajectories.png", dpi=150)
    plt.close(fig)
    (OUT / "paired_learning_curve.json").write_text(json.dumps(paired_comparison(), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        main()
    report()
