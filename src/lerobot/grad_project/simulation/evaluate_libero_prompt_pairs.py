"""Closed-loop language intervention with byte-identical initial observations.

Use task14 physics and initial states for BOTH instructions. Evaluate both
goal predicates explicitly, bypassing the wrapper's task-specific auto reset.
"""

import argparse
import hashlib
import json
import os
import random
import subprocess
from pathlib import Path

from lerobot.grad_project.simulation.public_libero_reference import (
    MODEL_ID, REVISION, ROOT, dataset_action_to_env, load_reference,
)

MOVING = "akita_black_bowl_2"
GOALS = {"A": "plate_1", "B": "akita_black_bowl_3"}
OUT = ROOT / "prompt_pairs_20261117"


def fingerprint(value):
    import numpy as np

    result = {}

    def visit(x, path):
        if isinstance(x, dict):
            for key in sorted(x):
                visit(x[key], f"{path}/{key}")
        else:
            array = np.ascontiguousarray(x)
            result[path] = {"shape": list(array.shape), "dtype": str(array.dtype),
                            "sha256": hashlib.sha256(array.tobytes()).hexdigest()}

    visit(value, "")
    return result


def max_streak(flags):
    best = current = 0
    for flag in flags:
        current = current + 1 if flag else 0
        best = max(best, current)
    return best


def render_report(out):
    import imageio.v2 as imageio
    import numpy as np
    import matplotlib
    from PIL import Image, ImageDraw

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = json.loads((out / "episodes.json").read_text())
    pairs = []
    for init in sorted({r["init"] for r in records}):
        pair = {r["prompt"]: r for r in records if r["init"] == init}
        if len(pair) != 2:
            continue
        assert pair["A"]["initial_fingerprint"] == pair["B"]["initial_fingerprint"]
        assert pair["A"]["physics_state_sha256"] == pair["B"]["physics_state_sha256"]
        pairs.append({"init": init, "identical_initial_input": True,
                      "both_lifted": all(r["lifted_20mm_for_10_steps"] for r in pair.values()),
                      "both_final_nearer_requested_goal": all(
                          r["final_goal_distance_xy_mm"][k] < r["final_goal_distance_xy_mm"]["B" if k == "A" else "A"]
                          for k, r in pair.items()),
                      "both_correct_ever": all(r["correct_ever"] for r in pair.values()),
                      "both_correct_final": all(r["correct_final"] for r in pair.values()),
                      "any_wrong_ever": any(r["other_ever"] for r in pair.values())})
    summary = {"model": MODEL_ID, "revision": REVISION, "physics_task_id": 14,
               "criterion": "20s closed-loop; both official On predicates checked each step; no auto reset",
               "lift_proxy": "moving bowl >=20mm above initial z for >=10 consecutive 20Hz steps",
               "pairs": pairs, "episodes": records}
    summary["counts"] = {
        "complete_pairs": len(pairs),
        "both_lifted": sum(p["both_lifted"] for p in pairs),
        "both_lifted_and_final_nearer_requested_goals": sum(
            p["both_lifted"] and p["both_final_nearer_requested_goal"] for p in pairs),
        "episodes_with_other_goal_predicate": sum(r["other_ever"] for r in records),
        "by_prompt": {k: {metric: sum(r[metric] for r in records if r["prompt"] == k)
                          for metric in ("correct_ever", "correct_final", "other_ever", "lifted_20mm_for_10_steps")}
                      for k in ("A", "B")},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if not pairs:
        return
    fig, axs = plt.subplots(len(pairs), 2, figsize=(11, 3.5 * len(pairs)), squeeze=False,
                            constrained_layout=True)
    html = '''<!doctype html><html lang="ko"><meta charset="utf-8"><title>같은 배치 · 지시문 A/B</title>
<style>body{max-width:1200px;margin:28px auto;padding:0 18px;background:#101923;color:#ecf2f8;font:17px/1.6 sans-serif}
a{color:#8bd0ff}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}video,img{width:100%}
section{background:#1b2a38;padding:18px;margin:25px 0}table{border-collapse:collapse}td,th{border:1px solid #566576;padding:8px}
@media(max-width:700px){.pair{grid-template-columns:1fr}}</style>
<h1>같은 초기 배치에서 지시문만 바꾼 폐루프 실행</h1>
<p>A: 접시에 놓기 · B: 뒤쪽 그릇에 쌓기. 환경·배치·시드·카메라·모델·추론 설정 동일.
모든 쌍의 초기 이미지와 로봇 상태 및 물리 상태 해시가 같음을 검사했다.
256×256 카메라 2개, 청크50/실행10, 20Hz, 각 400스텝(20초). 성공 이후에도 리셋하지 않고 계속 실행했다.</p>
<p>‘들어 올림’은 목표 그릇이 초기보다 20mm 이상 높게 0.5초 이상 유지된 경우다.
안정 파지 보증이 아닌 운반 여부 보조 기준이며, 모든 실패도 아래에 남겼다.
‘도달’은 공식 On 판정이 한 번 이상 참인 경우로, 안정된 놓기·복귀 성공과는 다르다.</p>
<table><tr><th>초기 배치</th><th>양쪽 들어 올림</th><th>양쪽 정답 도달</th><th>양쪽 마지막 정답</th><th>다른 목표 도달 있음</th></tr>'''
    for p in pairs:
        html += '<tr>' + ''.join(f'<td>{p[k]}</td>' for k in
                                 ("init", "both_lifted", "both_correct_ever", "both_correct_final", "any_wrong_ever")) + '</tr>'
    html += '</table>'
    counts = summary["counts"]
    html += f'<p>완료 {len(pairs)}쌍. 양쪽 들어 올림 {counts["both_lifted"]}쌍 중 마지막에 각각 지시된 목표에 더 가까운 경우 {counts["both_lifted_and_final_nearer_requested_goals"]}쌍. 다른 목표 On 판정 {counts["episodes_with_other_goal_predicate"]}회.</p>'
    html += '<p>목표에 더 가깝다는 사실은 정확한 배치·적층 성공을 뜻하지 않는다. 작은 방향 편향의 부재나 공동 학습의 인과 효과를 검증한 실험도 아니다. B도 A의 초기 배치를 사용했으므로 이전 B 전용 초기 배치 평가와 성공률을 직접 비교하지 않는다.</p>'
    for i, p in enumerate(pairs):
        init = p["init"]
        pair_coordinates = []
        sheet_path = out / f"init{init:02d}_comparison.jpg"
        if not sheet_path.exists():
            sheet = Image.new("RGB", (1024, 4 * 280), (20, 26, 32))
            draw = ImageDraw.Draw(sheet)
            for column, prompt in enumerate(("A", "B")):
                with imageio.get_reader(out / f"init{init:02d}_{prompt}.mp4") as reader:
                    for row, step in enumerate((0, 79, 119, 399)):
                        x, y = column * 512, row * 280
                        draw.text((x + 5, y + 3), f"init{init:02d} prompt {prompt} t={(step+1)/20:.2f}s", fill="white")
                        sheet.paste(Image.fromarray(reader.get_data(step)), (x, y + 24))
            sheet.save(sheet_path)
        html += f'<section><h2>초기 배치 {init}</h2><button onclick="this.parentElement.querySelectorAll(\'video\').forEach(v=>{{v.currentTime=0;v.play()}})">두 영상 처음부터 함께 재생</button><div class="pair">'
        for j, key in enumerate(("A", "B")):
            name = f"init{init:02d}_{key}"
            record = next(r for r in records if r["init"] == init and r["prompt"] == key)
            data = json.loads((out / f"{name}.json").read_text())
            trajectory = data["trajectory"]
            xy = np.array([r["positions"][MOVING][:2] for r in trajectory]) * 100
            pair_coordinates.append(xy)
            ax = axs[i, j]
            ax.plot(xy[:, 0], xy[:, 1], color="#2d83c5")
            ax.scatter(*xy[0], marker="x", c="black", label="start")
            ax.scatter(*xy[-1], marker="x", c="purple", label="end")
            for goal, obj in GOALS.items():
                pair_coordinates.append(np.array(data["initial"]["positions"][obj][:2])[None] * 100)
                ax.scatter(*(np.array(data["initial"]["positions"][obj][:2]) * 100),
                           c="green" if goal == key else "red", marker="*", s=100, label=f"goal {goal}")
            ax.set_title(f"init{init:02d} prompt {key}")
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(alpha=.25)
            ax.set_xlabel("world X (cm)")
            ax.set_ylabel("world Y (cm)")
            ax.legend(fontsize=8)
            html += f'<div><h3>지시문 {key}</h3><p>정답 도달: {record["correct_ever"]} / 다른 목표: {record["other_ever"]} / 마지막 정답: {record["correct_final"]}</p><video controls preload="metadata" src="{name}.mp4"></video><a href="{name}.json">물체 궤적·명령</a></div>'
        coordinates = np.concatenate(pair_coordinates)
        low, high = coordinates.min(axis=0) - 3, coordinates.max(axis=0) + 3
        for ax in axs[i]:
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(low[0], high[0])
            ax.set_ylim(low[1], high[1])
        html += f'</div><details><summary>같은 시점의 장면 비교</summary><img loading="lazy" src="{sheet_path.name}"></details></section>'
    fig.savefig(out / "paired_trajectories.png", dpi=130)
    plt.close(fig)
    html += '<h2>모든 쌍의 물체 이동 궤적</h2><p>초록 별=지시문 목표, 빨강 별=다른 목표. 별은 초기 위치.</p><img src="paired_trajectories.png"><p><a href="summary.json">전체 결과 JSON</a></p></html>'
    (out / "index.html").write_text(html)


def run(args):
    free = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", "0"], text=True)
    if int(free.strip()) < 8192:
        raise RuntimeError("Need 8GiB free GPU memory")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("LIBERO_CONFIG_PATH", str(Path("var/libero/setup_check/config").resolve()))
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from lerobot.envs.libero import LiberoEnv, _get_suite
    from lerobot.envs.utils import preprocess_observation
    from lerobot.grad_project.training.libero_pair_data import load_manifest
    from lerobot.processor import PolicyProcessorPipeline
    from lerobot.processor.env_processor import LiberoProcessorStep

    torch.set_num_threads(2)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    tasks = {t["key"]: t for t in load_manifest()["tasks"]}
    plan = {"model": MODEL_ID, "revision": REVISION, "physics_task_id": 14,
            "initial_states": list(range(args.pairs)), "prompts": {k: t["language"] for k, t in tasks.items()},
            "max_steps": 400, "seed_base": 20261116, "stop_on_success": False,
            "only_intervention": "task language; same physics task14 for both", "execute_steps": 10}
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    policy, pre, post, _ = load_reference(ROOT, "cuda")
    env_pre = PolicyProcessorPipeline(steps=[LiberoProcessorStep()])
    suite = _get_suite("libero_90")
    records = []

    def add_batch(value):
        return {k: add_batch(v) for k, v in value.items()} if isinstance(value, dict) else value[None]

    for init in range(args.pairs):
        reference_fingerprint = reference_state = None
        for key in ("A", "B"):
            seed = 20261116 + init
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            env = LiberoEnv(suite, 14, "libero_90", obs_type="pixels_agent_pos",
                            observation_width=256, observation_height=256, episode_length=400)
            try:
                env.init_state_id = init
                obs, _ = env.reset(seed=seed)
                native = env._env.env
                signature = fingerprint(obs)
                physical_state = np.asarray(native.sim.get_state().flatten())
                state_hash = hashlib.sha256(physical_state.tobytes()).hexdigest()
                if reference_fingerprint is None:
                    reference_fingerprint, reference_state = signature, state_hash
                else:
                    assert signature == reference_fingerprint, "Prompt pair initial observation differs"
                    assert state_hash == reference_state, "Prompt pair initial physical state differs"
                policy.reset()
                # Common flow noise stream begins after simulator initialization.
                torch.manual_seed(seed)

                def snapshot():
                    positions = {n: native.sim.data.body_xpos[native.obj_body_id[n]].copy()
                                 for n in (MOVING, *GOALS.values(), "akita_black_bowl_1")}
                    return {"positions": {k: v.tolist() for k, v in positions.items()},
                            "on": {k: bool(native._eval_predicate(["on", MOVING, goal])) for k, goal in GOALS.items()},
                            "goal_distance_xy_mm": {k: float(np.linalg.norm((positions[MOVING]-positions[goal])[:2])*1000) for k, goal in GOALS.items()}}

                initial = snapshot()
                name = f"init{init:02d}_{key}"
                trajectory = []
                with imageio.get_writer(out / f"{name}.mp4", fps=20) as writer:
                    for step in range(400):
                        batch = env_pre(preprocess_observation(add_batch(obs)))
                        batch["observation.images.wrist_image"] = batch.pop("observation.images.image2")
                        batch["task"] = [tasks[key]["language"]]
                        with torch.inference_mode():
                            action = post(policy.select_action(pre(batch)))[0].float().cpu().numpy()
                        env_action = dataset_action_to_env(action)
                        raw, _, _, _ = env._env.step(env_action)
                        obs = env._format_raw_obs(raw)
                        row = snapshot()
                        row.update(step=step, time_s=(step+1)/20, env_action=env_action.tolist(),
                                   dataset_action=action.tolist(),
                                   lift_mm=(row["positions"][MOVING][2]-initial["positions"][MOVING][2])*1000)
                        trajectory.append(row)
                        writer.append_data(np.concatenate([obs["pixels"][k][::-1, ::-1] for k in ("image", "image2")], axis=1))
                other = "B" if key == "A" else "A"
                record = {"init": init, "prompt": key, "seed": seed, "steps": len(trajectory),
                          "initial_fingerprint": signature, "physics_state_sha256": state_hash,
                          "correct_ever": any(r["on"][key] for r in trajectory),
                          "other_ever": any(r["on"][other] for r in trajectory),
                          "correct_final": trajectory[-1]["on"][key],
                          "other_final": trajectory[-1]["on"][other],
                          "lifted_20mm_for_10_steps": max_streak(r["lift_mm"]>=20 for r in trajectory)>=10,
                          "max_lift_mm": max(r["lift_mm"] for r in trajectory),
                          "first_correct_step": next((r["step"] for r in trajectory if r["on"][key]), None),
                          "first_other_step": next((r["step"] for r in trajectory if r["on"][other]), None),
                          "final_goal_distance_xy_mm": trajectory[-1]["goal_distance_xy_mm"]}
                (out / f"{name}.json").write_text(json.dumps({"initial": initial, "trajectory": trajectory, "record": record}))
                records.append(record)
                (out / "episodes.json").write_text(json.dumps(records, indent=2))
                print(json.dumps({k: v for k, v in record.items() if k != "initial_fingerprint"}), flush=True)
            finally:
                env.close()
        render_report(out)
    (out / "complete.txt").write_text("complete\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.pairs <= 50:
        parser.error("pairs must be 1..50")
    if args.report_only:
        render_report(args.output)
    else:
        run(args)
