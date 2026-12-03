"""Validate dynamic grid spawning and render floor-overlay on/off comparisons."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from lerobot.grad_project.simulation.five_block_goal_pair import CAMERAS, DEFAULT_CONFIG, make_env
from lerobot.grad_project.simulation.grid_zones import sample_layout, settings


def audit_samples(cfg, zones, count=1000, distractors=0):
    g = settings(cfg)
    by_id = {z.id: z for z in zones}
    coords = {(z.row, z.column) for z in zones}
    assert all((i, -j) in coords for i, j in coords)
    if g['layout'] == 'target_border':
        # The final filtered grid, not only the unfiltered candidate lattice,
        # must remain connected and cover every side of the target's 5mm moat.
        seen = {next(iter(coords))}
        frontier = list(seen)
        while frontier:
            i,j = frontier.pop()
            for di,dj in [(2,0),(-2,0),(0,2),(0,-2)]:
                point = (i+di,j+dj)
                if point in coords and point not in seen:
                    seen.add(point)
                    frontier.append(point)
        assert seen == coords, 'Disconnected zone islands'
        exclusion = np.array(cfg['target_inner_size'])/2 + cfg['target_border_width'] + g['target_clearance']
        for axis in [0,1]:
            for side in [-1,1]:
                for offset in np.linspace(-exclusion[1-axis]+1e-6, exclusion[1-axis]-1e-6, 61):
                    point = np.array(cfg['target_center'])
                    point[axis] += side*(exclusion[axis]+1e-7)
                    point[1-axis] += offset
                    assert any(np.all(point >= z.bounds[0]-1e-10) and np.all(point <= z.bounds[1]+1e-10)
                               for z in zones), 'Gap along target perimeter'
    assert np.all(zones[0].dimensions / max(cfg['block_size'][:2]) >= 1.5 - 1e-10)
    assert np.all(zones[0].dimensions / max(cfg['block_size'][:2]) <= 2. + 1e-10)
    coverage = {z.id: 0 for z in zones}
    min_gap = float('inf')
    for seed in range(count):
        start = zones[seed % len(zones)].id
        layout = sample_layout(cfg, zones, seed, start_zone=start, distractors=distractors)
        assert layout[cfg['order'][0]]['zone_id'] == start
        assert len({r['zone_id'] for r in layout.values()}) == len(layout)
        assert layout == sample_layout(cfg, zones, seed, start_zone=start, distractors=distractors)
        for r in layout.values():
            z = by_id[r['zone_id']]
            xy, ex = np.array(r['xy']), np.array(r['extent'])
            lo, hi = z.bounds
            assert np.all(xy - ex >= lo + g['boundary_padding'] - 1e-10)
            assert np.all(xy + ex <= hi - g['boundary_padding'] + 1e-10)
            exclusion = np.array(cfg['target_inner_size']) / 2 + cfg['target_border_width'] + g['target_clearance']
            assert np.any(np.abs(xy - cfg['target_center']) - ex >= exclusion)
            coverage[z.id] += 1
        xy = np.array([r['xy'] for r in layout.values()])
        dist = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
        np.fill_diagonal(dist, np.inf)
        min_gap = min(min_gap, float(dist.min()))
        assert dist.min() >= g['min_center_distance']
    try:
        sample_layout(cfg, zones, 0, start_zone='INVALID')
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid zone accepted')
    return dict(layouts=count, objects_per_layout=5+distractors, min_center_distance_m=min_gap,
                connected_and_full_target_perimeter=g['layout'] == 'target_border',
                zone_occupancy=coverage, checks='symmetry, rotated footprint containment, destination exclusion, distinct zones, spacing, reproducibility, explicit start zone, invalid ID')


def plan_view(report, output):
    """Unoccluded geometry diagram; distinct from the actual camera render."""
    img = Image.new('RGB', (900, 900), '#eef3f6')
    draw = ImageDraw.Draw(img)
    scale = 1000
    def box(xy, dims):
        x, y = xy
        dx, dy = dims
        return [(450+(y-dy/2)*scale, 450+(x-dx/2)*scale),
                (450+(y+dy/2)*scale, 450+(x+dx/2)*scale)]
    cfg = json.loads((output/'scene_config.json').read_text())
    outer = np.array(cfg['target_inner_size']) + 2*cfg['target_border_width']
    draw.rectangle(box(cfg['target_center'], outer), fill='#171a20')
    draw.rectangle(box(cfg['target_center'], cfg['target_inner_size']), fill='white')
    draw.text((450,450+cfg['target_center'][0]*scale), 'Target Area', fill='black',anchor='mm')
    for z in report['zones']:
        dims = [z['size'], z.get('size_y') or z['size']]
        draw.rectangle(box(z['center'],dims), outline='#247ca5', width=2)
        x,y=z['center']
        draw.text((450+y*scale,450+x*scale),z['id'],fill='black',anchor='mm')
    draw.text((20,20),'Geometry plan (no robot occlusion) | top = robot side',fill='black')
    img.save(output/'plan.png')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--distractors', type=int, default=0)
    p.add_argument('--physics-only', action='store_true')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(args.config.read_text())
    cfg['distractor_count'] = args.distractors
    cfg['show_zone_overlay'] = False
    path = args.output / 'scene_config.json'
    path.write_text(json.dumps(cfg, indent=2))
    env = make_env(config_path=path, render=not args.physics_only)
    try:
        env.reset()
        report = env.zone_report.copy()
        report['spawn_audit'] = audit_samples(cfg, env.zones, distractors=args.distractors)
        report['additional_distractor_audit'] = audit_samples(cfg, env.zones, distractors=2)
        report['layouts'] = []
        first_state = None
        for seed in range(3):
            env.layout_seed = seed
            env.start_zone = env.zones[seed % len(env.zones)].id
            env.reset()
            record = dict(seed=seed, spawn_layout=env.spawn_layout)
            state = env.sim.get_state().flatten().copy()
            if seed == 0:
                first_state = state.copy()
                first_layout = env.spawn_layout
                start_zone = env.start_zone
            for show in [False, True]:
                env.set_zone_overlay(show)
                np.testing.assert_array_equal(env.sim.get_state().flatten(), state)
                if not args.physics_only:
                    for cam in CAMERAS:
                        rgb = env.sim.render(width=512, height=512, camera_name=cam)[::-1].copy()
                        Image.fromarray(rgb).save(args.output / f'{seed}_{int(show)}_{cam}.jpg', quality=95)
            report['layouts'].append(record)
        env.set_zone_overlay(False)
        report['toggle_preserves_physics'] = True
    finally:
        env.close()
    other = make_env('stack', seed=0, config_path=path, render=False, start_zone=start_zone)
    try:
        other.reset()
        np.testing.assert_array_equal(first_state, other.sim.get_state().flatten())
        assert other.spawn_layout == first_layout
        report['task_pair_initial_physics_identical'] = True
    finally:
        other.close()
    report['status'] = 'passed'
    report['source_sha256'] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in
                             [Path(__file__), Path(__file__).with_name('grid_zones.py'),
                              Path(__file__).with_name('grid_zone_overlay.py'),
                              Path(__file__).with_name('five_block_goal_pair.py'), path]}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2))
    plan_view(report, args.output)
    rows = ''.join(f"<tr><td>{r['grid_y_world_x']:+.2f}</td><td>{r['left']}</td><td>{r['center']}</td><td>{r['right']}</td><td>{' '.join(r['ids'])}</td></tr>" for r in report['rows'])
    html = '''<!doctype html><meta charset="utf-8"><title>동적 스폰 구역</title>
<style>body{font:17px sans-serif;background:#17232c;color:#eee;margin:24px}img{width:32%;min-width:280px}td,th{padding:8px;border:1px solid #567}button,select{font-size:18px;padding:8px}</style>
<h1>동적 그리드 — TOTAL개, 구역 SIDE cm</h1>
<p>LAYOUT_NOTE</p>
<img src="plan.png" style="width:700px;max-width:100%"><p>구역 평면도 — 로봇 가림을 제외한 구조 확인용</p>
<p>그리드 X=world Y(좌우), 그리드 Y=world X(앞뒤). world Y=0 기준 좌우 대칭.<br>초기 배치 확인용 화면입니다. 모델 실행 결과가 아닙니다. 회색은 추가 방해 블록입니다.</p>
<select id="seed"><option>0</option><option>1</option><option>2</option></select>
<label><input type="checkbox" id="overlay" checked> 구역 경계·Zone ID·Target Area 표시</label>
<div><img id="agentview"><img id="topview"><img id="robot0_eye_in_hand"></div>
<p>외부 카메라 / 위에서 본 구역 / 손목 카메라. 학습용 수집에서는 오버레이 OFF.</p>
<table><tr><th>행 Y (m, world X)</th><th>왼쪽</th><th>중앙</th><th>오른쪽</th><th>ID</th></tr>ROWS</table>
<p>카메라 프러스텀과 설정된 스폰 범위 내 9개 지점의 파지·상공 자세/회전각 3종 IK를 검사했습니다.
이는 연속 이동 경로·동적 충돌·일시적 가림을 모두 보장하는 검사는 아닙니다.</p>
<a href="report.json">전체 검사 보고서</a>
<script>const s=document.getElementById('seed'),o=document.getElementById('overlay');function update(){for(const c of ['agentview','topview','robot0_eye_in_hand'])document.getElementById(c).src=s.value+'_'+Number(o.checked)+'_'+c+'.jpg';}s.onchange=o.onchange=update;update();</script>'''
    dims = ' × '.join(str(round(v*100,2)) for v in report['zone_dimensions_m'])
    note = (f"목표 선 바깥 {settings(cfg)['target_clearance']*1000:g}mm 이격, 목표 주위를 빈틈없이 이어지는 격자로 구성."
            if settings(cfg)['layout'] == 'target_border' else '중앙 정렬 격자입니다.')
    (args.output / 'index.html').write_text(html.replace('TOTAL',str(report['total_zones'])).replace('SIDE',dims).replace('ROWS',rows).replace('LAYOUT_NOTE',note))
    print(json.dumps(dict(status=report['status'], zones=report['total_zones'], audit=report['spawn_audit'], output=str(args.output))), flush=True)


if __name__ == '__main__':
    main()
