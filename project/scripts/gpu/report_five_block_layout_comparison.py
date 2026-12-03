"""Compare fixed-checkpoint train/validation rollouts and build a local video page.

Sustained object elevation is a diagnostic proxy, not a contact-confirmed grasp.
All episodes and failures are retained; unattempted later colors are not counted
as failed grasp attempts.
"""
import argparse
import html
import json
from pathlib import Path

import numpy as np

COLORS = ('red', 'yellow', 'wood', 'green', 'blue')
LABELS = dict(zip(COLORS, ('빨강', '노랑', '나무', '초록', '파랑')))


def sustained(mask, frames=10):
    count = 0
    for i, value in enumerate(mask):
        count = count + 1 if value else 0
        if count >= frames:
            return i - frames + 1
    return None


def analyze(folder):
    complete = (folder / 'summary.json').exists()
    summary = (json.loads((folder / 'summary.json').read_text()) if complete
               else {'episodes': json.loads((folder / 'episodes.json').read_text())})
    rows = []
    for episode in summary['episodes']:
        trace = json.loads((folder / f'trace_{episode["episode"]:03d}.json').read_text())
        assert len(trace) == episode['steps']
        positions = np.array([[r['geometry']['positions'][c] for c in COLORS] for r in trace])
        displacement = positions - positions[0]
        correct_counts = []
        for record in trace:
            flags = record['geometry'][episode['task'] + '_each']
            # A stack must be contiguous from the bottom; floating upper pairs
            # cannot count as a valid tower when its base has moved.
            count = (sum(flags) if episode['task'] == 'slot'
                     else next((i for i, ok in enumerate(flags) if not ok), len(flags)))
            correct_counts.append(count)
        max_correct = max([0] + [n for n in range(1, 6)
                                if sustained(np.asarray(correct_counts) >= n) is not None])
        per_color = {}
        for i, color in enumerate(COLORS):
            lift_frame = sustained(displacement[:, i, 2] >= .020)
            goal_frame = sustained([r['geometry'][episode['task'] + '_each'][i] for r in trace])
            per_color[color] = {
                'sustained_lift_proxy': lift_frame is not None,
                'first_lift_seconds': None if lift_frame is None else trace[lift_frame]['step'] / 20,
                'max_height_above_start_mm': float(displacement[:, i, 2].max() * 1000),
                'sustained_correct_goal': goal_frame is not None,
                'first_goal_seconds': None if goal_frame is None else trace[goal_frame]['step'] / 20,
                'correct_at_end': bool(episode['final_geometry'][episode['task'] + '_each'][i]),
            }
        rows.append({**episode, 'diagnostics': per_color,
                     'max_sustained_simultaneous_correct_blocks': max_correct})
    totals = {}
    for task in ('slot', 'stack'):
        subset = [r for r in rows if r['task'] == task]
        red_lift = [r for r in subset if r['diagnostics']['red']['sustained_lift_proxy']]
        totals[task] = {
            'episodes': len(subset), 'full_success': sum(r['success'] for r in subset),
            'red_lift_proxy_episodes': len(red_lift),
            'red_sustained_goal_episodes': sum(r['diagnostics']['red']['sustained_correct_goal'] for r in subset),
            'red_lift_then_goal_episodes': sum(
                r['diagnostics']['red']['sustained_correct_goal']
                and r['diagnostics']['red']['first_goal_seconds'] > r['diagnostics']['red']['first_lift_seconds']
                for r in red_lift),
            'blocks_with_lift_proxy': sum(
                r['diagnostics'][c]['sustained_lift_proxy'] for r in subset for c in COLORS),
            'blocks_correct_at_end': sum(sum(r['final_geometry'][task + '_each']) for r in subset),
            'best_sustained_correct_blocks_in_one_episode': max(
                (r['max_sustained_simultaneous_correct_blocks'] for r in subset), default=0),
        }
    return {'complete': complete, 'totals': totals, 'episodes': rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-root', type=Path, required=True)
    p.add_argument('--checkpoint-step', type=int, default=100000)
    args = p.parse_args()
    root = args.train_root
    step = args.checkpoint_step
    folders = {'train': root / f'rollout_train_{step:06d}', 'validation': root / f'rollout_{step:06d}'}
    results = {key: analyze(folder) for key, folder in folders.items()}
    output = root / f'layout_comparison_{step:06d}'
    output.mkdir(exist_ok=True)
    report = {'checkpoint_step': step, 'criteria': {
        'lift_proxy': 'object center >=20mm above first recorded state for >=10 consecutive steps (0.5s at20Hz); not contact-confirmed grasp',
        'sustained_goal': 'original task-specific geometry holds for>=10 consecutive steps',
        'max_progress': 'maximum simultaneous correct slots or contiguous correct stack from base, held>=0.5s; not full success',
        'denominator': 'first-red lift is per episode, not per grasp attempt; later unattempted colors are not grasp failures',
        'scope': 'five episodes/task/split, exploratory; different layouts, same checkpoint and execution settings'},
        'results': results}
    (output / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    page = '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>학습·검증 배치 비교</title><style>body{font-family:system-ui,sans-serif;background:#111827;color:#eef2ff;padding:24px;max-width:1500px;margin:auto}table{border-collapse:collapse;width:100%}th,td{padding:10px;border:1px solid #475569;text-align:left}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:16px}article{background:#1f2937;border-radius:12px;padding:14px}video{width:100%;background:black}a{color:#93c5fd}p{color:#cbd5e1}select,button{padding:8px;font-size:16px}nav{position:sticky;top:0;background:#111827ef;padding:12px 0;z-index:1}</style>'''
    page += f'<h1>{step:,}스텝 · 학습 배치와 검증 배치 비교</h1><p>같은 모델·실행 조건. 각 조건 Task1 5개 + Task2 5개.<br>왼쪽 외부 카메라 / 오른쪽 손목 카메라. 각 영상 최대 3분.</p>'
    if not all(r['complete'] for r in results.values()):
        page += f'<p><strong>평가 진행 중 — 학습 배치 {len(results["train"]["episodes"])}/10개 완료. 현재 표는 완료된 사례만 집계한 중간 결과입니다.</strong></p>'
    page += '<p>들어올림 지표: 블록 중심이 시작보다 2cm 이상 높은 상태를 0.5초 유지. 접촉을 확인한 파지 성공률은 아닙니다. 첫 번째 빨강만 에피소드별로 비교하며, 시도하지 않은 후속 블록을 파지 실패로 세지 않습니다.</p>'
    page += '<table><tr><th>배치 / 작업</th><th>전체 성공</th><th>빨강 들어올림</th><th>들어올린 블록 수</th><th>빨강 목표 유지</th><th>종료 시 목표 블록</th></tr>'
    for split, label in [('train', '학습'), ('validation', '검증')]:
        for task, task_label in [('slot', 'Task1'), ('stack', 'Task2')]:
            t = results[split]['totals'][task]
            n = t['episodes']
            if n == 0:
                page += f'<tr><td>{label} / {task_label}</td><td colspan="5">평가 대기 중</td></tr>'
                continue
            page += f'<tr><td>{label} / {task_label}</td><td>{t["full_success"]}/{n}</td><td>{t["red_lift_proxy_episodes"]}/{n}</td><td>{t["blocks_with_lift_proxy"]}/{5*n}</td><td>{t["red_sustained_goal_episodes"]}/{n}</td><td>{t["blocks_correct_at_end"]}/{5*n}</td></tr>'
    page += '</table><nav>재생 속도 <select id="speed"><option>1</option><option>2</option><option>4</option><option>8</option></select>× <button id="pause">모두 정지</button> · <a href="#train">학습 배치</a> · <a href="#validation">검증 배치</a></nav>'
    for split, label in [('train', '학습'), ('validation', '검증')]:
        page += f'<h2 id="{split}">{label} 배치</h2>'
        for task, task_label in [('slot', 'Task1 · 슬롯'), ('stack', 'Task2 · 적층')]:
            page += f'<h3>{task_label}</h3><div class="grid">'
            for row in results[split]['episodes']:
                if row['task'] != task:
                    continue
                lifted = ' · '.join(LABELS[c] for c in COLORS if row['diagnostics'][c]['sustained_lift_proxy']) or '없음'
                goals = ' → '.join(LABELS[c] for c in row['placed_order']) or '없음'
                url = '../' + folders[split].name + '/' + row['video']
                assert (folders[split] / row['video']).exists()
                page += f'<article><h3>EP{row["episode"]:03d} · {"전체 성공" if row["success"] else "미완료"}</h3><video src="{html.escape(url, quote=True)}" controls playsinline preload="none"></video><p>들어올림 지표 해당: {lifted}<br>목표 도달 기록: {goals}<br>동시에 올바른 배치/적층 최대: {row["max_sustained_simultaneous_correct_blocks"]}/5 (0.5초 이상 유지)</p></article>'
            page += '</div>'
    page += '''<script>const vs=[...document.querySelectorAll('video')],s=document.querySelector('#speed');s.onchange=()=>vs.forEach(v=>v.playbackRate=Number(s.value));document.querySelector('#pause').onclick=()=>vs.forEach(v=>v.pause());vs.forEach(v=>v.addEventListener('play',()=>{vs.forEach(w=>{if(w!==v)w.pause()});v.playbackRate=Number(s.value)}));</script></html>'''
    (output / 'index.html').write_text(page)
    print(json.dumps({k: v['totals'] for k, v in results.items()}, indent=2))


if __name__ == '__main__':
    main()
