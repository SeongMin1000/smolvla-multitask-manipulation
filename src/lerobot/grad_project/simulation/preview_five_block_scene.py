"""Render initial layouts and explicitly constructed goal illustrations (no rollout)."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.simulation.five_block_goal_pair import CAMERAS, DEFAULT_CONFIG, make_env


def capture(env, output, name):
    for cam in CAMERAS:
        rgb = env.sim.render(width=512, height=512, camera_name=cam)[::-1].copy()
        Image.fromarray(rgb).save(output / f"{name}_{cam}.jpg", quality=95)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=lerobot_root() / "var/custom_goal_pair/five_block_scene_v4")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for seed in args.seeds:
        expected = None
        for task in ("slot", "stack"):
            env = make_env(task, seed, config_path=args.config)
            try:
                env.reset()
                for _ in range(30):
                    obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.]))
                geo = env.geometry()
                assert not geo["slot"] and not geo["stack"]
                state = env.sim.get_state().flatten().copy()
                hashes = {cam: hashlib.sha256(obs[cam + "_image"].tobytes()).hexdigest() for cam in CAMERAS}
                if task == "slot":
                    expected = (state, hashes)
                    capture(env, args.output, f"initial_{seed:03d}")
                    records.append(dict(seed=seed, positions=geo["positions"], hashes=hashes))
                else:
                    np.testing.assert_array_equal(state, expected[0])
                    assert hashes == expected[1]
            finally:
                env.close()

    # These states are constructed only to illustrate targets and test predicates.
    # They are NOT actions, demonstrations, model rollouts or training data.
    examples = {}
    for task in ("slot", "stack"):
        env = make_env(task, 0, config_path=args.config)
        try:
            env.reset()
            for i, name in enumerate(env.order):
                xy = env.slots[i] if task == "slot" else env.center
                z = env.cfg["table_z"] + env.half[2] + (0 if task == "slot" else i * .02)
                env.sim.data.set_joint_qpos(env.blocks[name].joints[0], np.r_[xy, z + .0002, 1, 0, 0, 0])
            env.sim.forward()
            for _ in range(80):
                env.step(np.array([0, 0, 0, 0, 0, 0, -1.]))
            geo = env.geometry()
            assert geo[task] and not geo["stack" if task == "slot" else "slot"], geo
            capture(env, args.output, "example_" + task)
            examples[task] = geo
            # A block at target xy without support must not be counted as success.
            qpos = env.sim.data.get_joint_qpos(env.blocks["blue"].joints[0]).copy()
            qpos[2] += .10
            env.sim.data.set_joint_qpos(env.blocks["blue"].joints[0], qpos)
            env.sim.forward()
            assert not env._check_success()
        finally:
            env.close()
    report = dict(status="environment_preview_passed", initial_layouts=records,
                  paired_tasks_identical=True, constructed_goal_checks=examples,
                  unsupported_block_rejected=True, learned_rollouts=0, demonstrations_collected=0,
                  config=json.loads(args.config.read_text()))
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    options = "".join(f'<option value="initial_{s:03d}">초기 배치 {s}</option>' for s in args.seeds)
    html = '''<!doctype html><html lang="ko"><meta charset="utf-8">
<title>5블록 슬롯 / 중앙 적층 환경</title>
<style>body{background:#15202b;color:#e9f0f5;font:17px sans-serif;margin:24px}
button,select{font-size:18px;padding:8px} .views{display:flex;gap:12px} figure{margin:0;flex:1;min-width:0}
img{width:100%}figcaption{padding:8px} .note{background:#2c3c4d;padding:16px;line-height:1.6}
@media(max-width:850px){.views{display:block}}</style>
<h1>5색 블록 · 슬롯 배치 / 중앙 적층</h1>
<p>80×80cm 작업판 / 목표 구역 내부 20×10cm / 검은 선 두께 2cm / 블록 4×4×2cm.</p>
<p>목표 구역의 로봇 쪽 내부 경계는 작업판의 로봇 쪽 가장자리에서 25cm. 순서: 빨강 → 노랑 → 나무 → 초록 → 파랑.</p>
<select id="scene">OPTIONS<option value="example_slot">Task 1 목표 모습 (구성 예시)</option>
<option value="example_stack">Task 2 목표 모습 (구성 예시)</option></select>
<p id="status" class="note"></p>
<div class="views"><figure><img id="agentview"><figcaption>외부 카메라</figcaption></figure>
<figure><img id="topview"><figcaption>위에서 본 배치 — 확인용 추가 카메라</figcaption></figure>
<figure><img id="robot0_eye_in_hand"><figcaption>손목 카메라</figcaption></figure></div>
<p class="note">Task 1과 Task 2의 초기 장면은 동일합니다. 배치 목표는 3개+2개 배열이며 중앙에는 적층 위치가 있습니다.
이 페이지에서는 SLOT_VISIBILITY. STACK_VISIBILITY.
별도 받침 블록은 없습니다. 목표 모습은 블록을 해당 위치에 직접 배치한 설명용 화면이며,
로봇이 수행한 결과가 아닙니다. 현재 학습·시연 수집·5블록 수행 평가는 시작하지 않았습니다.</p>
<script>const s=document.getElementById('scene');function update(){for(const c of ['agentview','topview','robot0_eye_in_hand']){
document.getElementById(c).src=s.value+'_'+c+'.jpg';}
document.getElementById('status').textContent=s.value.startsWith('example')?
'목표 배치 설명용 이미지입니다. 성공 시연이나 모델 실행 결과가 아닙니다.':
'두 작업이 공유하는 초기 배치입니다. 5개 블록은 모두 움직일 수 있으며 목표 구역은 비어 있습니다.';}
s.onchange=update;update();</script></html>'''
    visibility = "색상별 슬롯 선을 표시합니다" if report["config"].get("show_slot_markers", True) else "색상별 슬롯 선을 숨겼습니다"
    stack_visibility = "중앙 점을 표시합니다" if report["config"].get("show_stack_marker", True) else "적층 위치의 중앙 점도 숨겼습니다"
    (args.output / "index.html").write_text(html.replace("OPTIONS", options).replace("SLOT_VISIBILITY", visibility).replace("STACK_VISIBILITY", stack_visibility))
    print(json.dumps({"status": report["status"], "layouts": len(records), "output": str(args.output)}))


if __name__ == "__main__":
    main()
