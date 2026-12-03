"""Verify and display the20 complete action replays, retaining every result."""
import csv
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from lerobot.grad_project.simulation.full_expert_replay import OUT, COLORS, rows_for, score, save


def video_check(item):
    path, expected, width = item
    stream = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,nb_frames,duration', '-of', 'json', str(path)]))['streams'][0]
    assert int(stream['nb_frames']) == expected, (path, stream, expected)
    assert stream['width'] == width and stream['height'] == 480
    assert abs(float(stream['duration'])-expected/10) < .002
    subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-i', str(path), '-f', 'null', '-'], check=True)
    return {'file': path.name, **stream}


def main():
    cases = json.loads((OUT/'cases.json').read_text())
    protocol = json.loads((OUT/'protocol.json').read_text())
    boundary = {r['episode']:r for r in json.loads((OUT/'task1_boundary_audit.json').read_text())}
    towers = {r['episode']:r for r in json.loads((OUT/'task2_tower_audit.json').read_text())}
    digest = hashlib.sha256((OUT/'cases.json').read_bytes()).hexdigest()
    assert digest == protocol['cases_sha256']
    for path, sha in protocol['source_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha
    results, media, alignment = [], [], []
    for case in cases:
        ep = case['episode']
        result = json.loads((OUT/f'ep{ep}_result.json').read_text())
        trace = json.loads((OUT/f'ep{ep}_trace.json').read_text())
        rows = rows_for(ep)
        assert len(rows) == case['frames'] == result['recorded_frames']
        assert len(trace) == len(rows)+150 and result['layout_sha256'] == digest
        assert [r['step'] for r in trace] == list(range(len(trace)))
        assert abs(trace[-1]['time_s']-len(trace)/30) < 1e-9
        actions = np.array([r['action'] for r in rows])
        np.testing.assert_array_equal(np.array([r['command'] for r in trace[:len(rows)]]), actions)
        np.testing.assert_array_equal(np.array([r['command'] for r in trace[len(rows):]]), np.tile(actions[-1], (150,1)))
        assert np.isfinite(np.array([r['state'] for r in trace])).all()
        for k,v in score(trace, case).items():
            assert result[k] == v, (ep, k)
        assert result['during_recording'] == score(trace[:len(rows)], case)
        # Independently compare the extracted reference clip's first frame to the source snapshot.
        cap = cv2.VideoCapture(str(OUT/f'ep{ep}_real_top.mp4'))
        ok, im = cap.read()
        cap.release()
        assert ok
        mae = float(np.abs(im.astype(float)-cv2.imread(str(OUT/f'ep{ep}_initial_real.png')).astype(float)).mean())
        assert mae < 4, (ep, mae)
        alignment.append({'episode': ep, 'reference_video_initial_frame_mae': mae})
        result['per_color'] = {}
        result['boundary_audit'] = boundary.get(ep)
        result['tower_audit'] = towers.get(ep)
        for j,c in enumerate(COLORS):
            lift = result['lift_s'][c] is not None
            place = (boundary[ep]['final_stable']['boundary_20mm_flat'][j] if case['task'] == 1
                     else c in towers[ep]['final_stable_bottom_to_top'])
            result['per_color'][c] = {'lift': lift, 'final_task_geometry_ok': place,
                'status': '성' if place else ('놓' if lift else '파지 미성립'),
                'slot_image_error_mm': result['final_reference_error_mm'][c]}
        results.append(result)
        media += [(OUT/f'ep{ep}_sim.mp4', (len(trace)+2)//3, 1280)]
        media += [(OUT/f'ep{ep}_real_{cam}.mp4', (len(rows)+2)//3, 640) for cam in ['top','wrist']]
    with ThreadPoolExecutor(max_workers=2) as pool:
        checked = list(pool.map(video_check, media))
    summary = {}
    for task in [1,2]:
        group = [r for r in results if r['task'] == task]
        summary[f'task{task}'] = {
            'runs': len(group), 'full_geometry_success': sum(r['full_geometry_success'] for r in group),
            'full_success_during_recording': sum(r['during_recording']['full_geometry_success'] for r in group),
            'all_five_lifted': sum(r['lifted_colors'] == 5 for r in group),
            'lifts_total': sum(r['lifted_colors'] for r in group),
            'per_color_lifts': {c: sum(r['lift_s'][c] is not None for r in group) for c in COLORS},
            'best_flat_separate_counts': [r['best_flat_separate_count'] for r in group],
            'best_flat_ordered_tower_counts': [r['best_flat_ordered_tower'] for r in group],
            'best_image_reference_slot_counts': [r['best_image_reference_slot_count'] for r in group] if task == 1 else None,
            'full_image_reference_slot_success': sum(r['image_reference_slots_success'] for r in group) if task == 1 else None,
            'final_per_color_geometry_ok': {c: sum(r['per_color'][c]['final_task_geometry_ok'] for r in group) for c in COLORS}}
        if task==1:
            summary['task1']['secondary_boundary_20mm_full_runs']=sum(r['boundary_audit']['full_five_verified_s']['boundary_20mm'] is not None for r in group)
            summary['task1']['secondary_boundary_20mm_flat_full_runs']=sum(r['boundary_audit']['full_five_verified_s']['boundary_20mm_flat'] is not None for r in group)
            summary['task1']['secondary_slot_full_runs']={str(n):sum(r['boundary_audit']['full_five_verified_s'][f'slot_{n}mm'] is not None for r in group) for n in [10,15,20]}
        else:
            summary['task2']['stable_physical_tower_counts']=[r['tower_audit']['best_stable_physical_tower'] for r in group]
    save(OUT/'results.json', results)
    save(OUT/'summary.json', summary)
    save(OUT/'verification.json', {'all20_source_actions_exact': True, 'single_initial_reset_only_source_review': True,
        'frozen_layouts_and_calibration_hashes': True, 'complete_60_videos_decoded': checked,
        'reference_video_frame_alignment': alignment, 'all_metrics_recalculated': True,
        'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('full_expert_replay.py')]}})
    with (OUT/'results.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['task','episode','recorded_seconds','strict_five_block_success','lift_count','strict_flat_separate','ordered_prefix_tower','strict_image_slot_count','boundary20mm_count','boundary20mm_flat_count','slot15mm_count','physical_tower',*[c+'_status' for c in COLORS]])
        for r in results:
            b=r['boundary_audit']['best_simultaneous_counts'] if r['boundary_audit'] else {}
            w.writerow([r['task'],r['episode'],r['recorded_seconds'],r['full_geometry_success'],r['lifted_colors'],r['best_flat_separate_count'],r['best_flat_ordered_tower'],r['best_image_reference_slot_count'],b.get('boundary_20mm'),b.get('boundary_20mm_flat'),b.get('slot_15mm'),r['tower_audit']['best_stable_physical_tower'] if r['tower_audit'] else None,*[r['per_color'][c]['status'] for c in COLORS]])
    (OUT/'index.html').write_text(HTML.replace('__RESULTS__',json.dumps(results)).replace('__SUMMARY__',json.dumps(summary)))
    root=Path('/home/eslab/lerobot/var/sim/wrist_refine_color_guarded_20261112')
    link=root/'full_expert_replay'
    if not link.exists():
        link.symlink_to('../'+OUT.name, target_is_directory=True)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


HTML='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>20개 전체 시연 — 실제 / MuJoCo 액션 재생</title>
<style>body{background:#121720;color:#e8edf3;font:16px system-ui;margin:24px auto;max-width:1400px;padding:0 18px}h1{font-size:25px}.muted{color:#aebdce;line-height:1.6}button,select{background:#28364a;color:white;border:1px solid #516078;border-radius:6px;padding:9px;margin:3px;cursor:pointer}video{width:100%;background:#000;display:block}.row{display:grid;grid-template-columns:1fr 1fr;gap:12px}.panel{background:#202a39;padding:8px;border-radius:8px;margin:10px 0}.bar{position:sticky;top:0;background:#121720ee;padding:10px;z-index:4}input[type=range]{width:70%}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid #3c4b61;padding:9px;text-align:left}tr:hover{background:#27344a}a{color:#8ac6ff}#status{line-height:1.8}.pill{display:inline-block;background:#273b53;padding:8px;margin:6px;border-radius:7px}@media(max-width:750px){.row{grid-template-columns:1fr}table{font-size:11px}td,th{padding:5px}}</style>
<h1>5개 블록 전체 시연 20개: 실제 영상과 MuJoCo 액션 재생</h1>
<p class="muted">Task1 10개 · Task2 10개. <b>모델 추론 없음.</b> 시작 상태를 한 번 맞춘 뒤 저장된 action을 30Hz로 전부 실행했습니다. 도중에 실제 관절값으로 덮어쓰거나 블록을 붙이지 않습니다. 시뮬레이션 마지막 5초는 최종 명령 유지 구간이며 원본 영상은 마지막 프레임에서 멈춥니다.</p>
<div id="summary"></div><div class="bar"><select id="episode"></select><button id="play">동시 재생</button><button id="pause">정지</button><button id="zero">처음</button><select id="speed"><option value="0.25">0.25배</option><option value="0.5">0.5배</option><option value="1" selected>1배</option><option value="2">2배</option></select><br><input id="seek" type="range" min="0" max="1" step="0.1" value="0"><span id="clock">0초</span><div id="loading"></div></div>
<div class="row"><div class="panel">실제 데이터셋 · Top<video id="realTop" muted playsinline></video></div><div class="panel">실제 데이터셋 · Wrist<video id="realWrist" muted playsinline></video></div></div>
<div class="panel">MuJoCo · 같은 action 전체 재생 (왼쪽 Top / 오른쪽 Wrist)<video id="sim" muted playsinline></video></div>
<div id="status" class="panel"></div>
<details><summary>이 시연 초기 배치 / 실제 최종 위치 비교</summary><img id="initial" style="width:100%"><div class="row"><img id="actualFinal" style="width:100%"><img id="simFinal" style="width:100%"></div></details>
<h2>전체 결과 — 행을 누르면 영상 선택</h2><p class="muted">파지: 양쪽 집게 접촉을 유지한 채 중심 높이 3.5cm 이상을 0.33초 유지. Task1: 경계 침범 2cm 이내, 바닥 지지·집게 비접촉·5초 안정인 구역 배치와, 평평함(기울기15도 이내)까지 요구하는 결과를 구분했습니다. 슬롯 근접은 원본 마지막 영상에서 추정한 색상별 중심과 15mm 이내인 경우. Task2: 실제 접촉으로 지지된 탑을 5초 유지. 빠진 색상이 있는 4단 탑도 별도 표시하지만 5개 완료는 다섯 색상이 모두 쌓여야 합니다. 이 수치는 시뮬 재현 검사이며 실물/모델 성공률이 아닙니다.</p>
<table><thead><tr><th>Task / ep</th><th>원본 길이</th><th>파지</th><th>Task1 구역 배치 / 평평</th><th>Task2 안정 적층 최대</th><th>슬롯 15mm 근접 최대</th><th>5개 완료</th></tr></thead><tbody id="table"></tbody></table>
<p class="muted">초기 배치·Task1 기준 위치는 영상으로 추정했으며, 실측 3D 좌표가 아닙니다. 기존 카메라·관절 변환과 마찰 0.5를 고정했습니다. 그림이 비슷하더라도 센서·물리 보정이 완벽하다는 뜻은 아닙니다. Task1 경계 2cm 허용 결과는 사후 보충 분석이며, 처음의 엄격한 전체 내부 판정도 JSON에 그대로 남겼습니다. 슬롯 오차는 실측 정확도가 아니라 영상 추정 기준입니다.</p>
<p><a href="results.csv">결과 CSV</a> · <a href="summary.json">요약</a> · <a href="protocol.json">실험 조건</a> · <a href="verification.json">검증 기록</a></p>
<script>
const results=__RESULTS__,summary=__SUMMARY__;
const $=id=>document.getElementById(id), videos=[$('realTop'),$('realWrist'),$('sim')];let urls=[],generation=0;
$('summary').innerHTML=`<span class="pill">Task1 · 5개 구역 배치 ${summary.task1.secondary_boundary_20mm_full_runs}/10 · 평평하게 배치 ${summary.task1.secondary_boundary_20mm_flat_full_runs}/10</span><span class="pill">Task2 · 5단 적층 ${summary.task2.full_geometry_success}/10</span>`;
for(const r of results){let o=document.createElement('option');o.value=r.episode;o.textContent=`Task${r.task} · episode ${r.episode}`;$('episode').append(o);let tr=document.createElement('tr');tr.innerHTML=`<td>Task${r.task} / ${r.episode}</td><td>${r.recorded_seconds.toFixed(1)}초</td><td>${r.lifted_colors}/5</td><td>${r.task===1?r.boundary_audit.best_simultaneous_counts.boundary_20mm+'/5 · '+r.boundary_audit.best_simultaneous_counts.boundary_20mm_flat+'/5':'—'}</td><td>${r.task===2?r.tower_audit.best_stable_physical_tower+'단':'—'}</td><td>${r.task===1?r.boundary_audit.best_simultaneous_counts.slot_15mm+'/5':'—'}</td><td>${r.task===1?(r.boundary_audit.full_five_verified_s.boundary_20mm_flat!==null?'평평 배치 완료':'미완료'):(r.full_geometry_success?'5단 완료':'미완료')}</td>`;tr.onclick=()=>{$('episode').value=r.episode;load()};$('table').append(tr)}
function pause(){videos.forEach(v=>v.pause())}
async function load(){const g=++generation;pause();urls.forEach(URL.revokeObjectURL);urls=[];const ep=Number($('episode').value),r=results.find(x=>x.episode===ep);$('loading').textContent='전체 영상 불러오는 중…';$('initial').src=`ep${ep}_initial_compare.jpg`;$('actualFinal').src=`ep${ep}_final_real.png`;$('simFinal').src=`ep${ep}_final_sim.jpg`;
 $('status').innerHTML=`Task${r.task} · ep${ep} · 원본 ${r.recorded_seconds.toFixed(1)}초 + 유지 5초<br>`+['red','yellow','wood','green','blue'].map((c,i)=>{let d=r.per_color[c];return `${['빨강','노랑','나무','초록','파랑'][i]}: ${d.status}${r.task===1?' / 원본 최종 위치와 '+d.slot_image_error_mm.toFixed(1)+'mm':''}`}).join(' · ');
 try{const names=[`ep${ep}_real_top.mp4`,`ep${ep}_real_wrist.mp4`,`ep${ep}_sim.mp4`];const blobs=await Promise.all(names.map(async n=>{let x=await fetch(n);if(!x.ok)throw Error(n);return x.blob()}));if(g!==generation)return;urls=blobs.map(URL.createObjectURL);await Promise.all(videos.map((v,i)=>new Promise((resolve,reject)=>{v.onloadedmetadata=resolve;v.onerror=reject;v.src=urls[i];v.load()})));videos.forEach(v=>v.playbackRate=Number($('speed').value));$('seek').max=$('sim').duration;$('seek').value=0;$('loading').textContent='준비 완료 · 동시 재생 버튼을 누르세요';history.replaceState(null,'',`?episode=${ep}`)}catch(e){$('loading').textContent='영상 로딩 오류: '+e}}
$('episode').onchange=load;$('pause').onclick=pause;$('play').onclick=()=>videos.forEach(v=>{if(v.currentTime<v.duration-.04)v.play().catch(console.error)});$('zero').onclick=()=>{pause();videos.forEach(v=>v.currentTime=0)};$('speed').onchange=()=>videos.forEach(v=>v.playbackRate=Number($('speed').value));$('seek').oninput=()=>{pause();videos.forEach(v=>v.currentTime=Math.min(Number($('seek').value),Math.max(0,v.duration-.04)))};
setInterval(()=>{const t=$('sim').currentTime;$('seek').value=t;$('clock').textContent=t.toFixed(1)+' / '+($('sim').duration||0).toFixed(1)+'초';if(!$('sim').paused){for(const v of videos.slice(0,2)){if(t>=v.duration-.05){v.pause();v.currentTime=v.duration-.04}else if(Math.abs(v.currentTime-t)>.15)v.currentTime=t}}},100);
const ep=new URLSearchParams(location.search).get('episode');if(results.some(r=>String(r.episode)===ep))$('episode').value=ep;load();
</script></html>'''


if __name__=='__main__':
    main()
