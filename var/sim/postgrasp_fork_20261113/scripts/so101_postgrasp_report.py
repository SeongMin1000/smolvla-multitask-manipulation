import json,shutil,html
from pathlib import Path
import cv2,numpy as np
P=Path('/home/eslab/lerobot/var/sim/postgrasp_fork_20261113')
rows=json.loads((P/'results.json').read_text())
def fmt(v): return '없음' if v is None else f'{v:.2f}'
trs=''.join(f"<tr><td>{r['episode']}</td><td>{'시연 명령 재생' if r['condition']=='expert' else '865 모델'}</td><td>{fmt(r['released_xy_error_mm'])} mm</td><td>{fmt(r['stable_release_s'])}초</td><td>{fmt(r['return_clearance_s'])}초</td></tr>" for r in rows)
parts=[];sheets=[]
for ep in [353,372]:
    parts.append(f'<h2>에피소드 {ep} — 같은 자연 파지 상태에서 시작</h2><button onclick="sync({ep})">두 영상 처음부터 함께 재생</button><button onclick="pause({ep})">정지</button><div class="pair">')
    for mode,label in [('expert','실제 시연 명령 → 시뮬 실행'),('model','865 모델 예측 → 시뮬 실행')]:
        parts.append(f'<section><h3>{label}</h3><video data-ep="{ep}" controls preload="metadata" src="ep{ep}_{mode}.mp4"></video></section>')
        cap=cv2.VideoCapture(str(P/f'ep{ep}_{mode}.mp4'));frames=[]
        for t in [0,3,6,9]:
            cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,frame=cap.read();assert ok
            frame=cv2.resize(frame[:,:640],(384,288));cv2.putText(frame,f'{ep} {mode} {t}s',(8,25),0,.6,(0,0,0),4);cv2.putText(frame,f'{ep} {mode} {t}s',(8,25),0,.6,(255,255,255),1);frames.append(frame)
        cap.release();sheets.append(np.hstack(frames))
    parts.append('</div>')
cv2.imwrite(str(P/'trajectory_contact_sheet.jpg'),np.vstack(sheets))
probe=''
if (P/'camera_probe_summary.json').exists():
    rs=json.loads((P/'camera_probe_summary.json').read_text());probe='<h2>파지 직후 화면 교체 진단</h2><p>관절 상태는 같은 시뮬 값. 3개 노이즈 시드. 50개 명령 × 첫 5개 관절의 시연 대비 평균 절대오차. 실제 영상을 넣는 것은 고정 입력 진단이며 시뮬 실행이나 성공률이 아님.</p><table><tr><th>장면</th><th>Top</th><th>손목</th><th>평균 오차</th></tr>'
    for r in rs:probe+=f"<tr><td>{r['episode']}</td><td>{r['top']}</td><td>{r['wrist']}</td><td>{r['mean_mae_deg']:.2f}°</td></tr>"
    probe+='</table>'
page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>파지 직후 시연 명령과 865 비교</title><style>body{background:#f7f7f7;color:#17202a;font:17px/1.6 system-ui;max-width:1500px;margin:24px auto;padding:20px}table{border-collapse:collapse;background:white}td,th{padding:9px 18px;border:1px solid #ccc}.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}video{width:100%;background:#111}section{min-width:0}button{padding:10px;margin:8px}h2{margin-top:36px}.note{background:#fff3cd;padding:16px}img{max-width:100%}@media(max-width:800px){.pair{grid-template-columns:1fr}}</style><h1>Task2 빨강: 파지 직후부터 무엇이 달라지는가</h1><p>같은 최신 보정 후보 설정에서 블록을 실제 접촉으로 잡아 올린 뒤, 팔·블록 위치와 속도·제어 상태 전체를 복제했다. 시연 명령과 865 모델을 각각 20초 실행했다. 모델은 latest_only, 청크50, 잔량20%에서 요청, 응답지연120ms 가정. 두 조건 첫4틱은 같은 닫기 명령을 유지한다.</p><p class="note">두 과거 장면·모델 실행 시드1개. Task2 빨강 첫 놓기 검사이며 Task1 슬롯이나 5단 적층 성공률이 아니다. 기본 앱 설정은 바꾸지 않았다. 시연 재생 성공이 물리 보정 전체의 정확성을 보장하지 않는다.</p><table><tr><th>장면</th><th>명령 출처</th><th>안정적으로 놓았을 때 중앙 오차</th><th>놓은 시각</th><th>블록에서 팔이 빠진 시각</th></tr>'''+trs+'</table><p>시각은 파지 상태에서 분기한 뒤 경과시간. 놓기: 바닥 접촉·집게 접촉 없음·블록 중심 높이15mm 미만·프레임 이동0.5mm 미만을 0.5초 유지. 팔 이탈: 놓기 시점보다 집게 중심8cm 상승 및 블록과10cm 거리, 10프레임 유지. 정확한 OBSERVE 자세 복귀 판정은 아니다.</p>'+''.join(parts)+probe+'''<h2>시간별 Top 화면</h2><img src="trajectory_contact_sheet.jpg"><p><a href="results.json">실행 결과 JSON</a> · <a href="forks.json">초기 파지 상태</a> · <a href="protocol.json">검사 조건</a> · <a href="camera_probe_rows.json">화면 교체 상세</a></p><script>function sync(ep){document.querySelectorAll(`[data-ep="${ep}"]`).forEach(v=>{v.currentTime=0;v.play()})}function pause(ep){document.querySelectorAll(`[data-ep="${ep}"]`).forEach(v=>v.pause())}</script></html>'''
(P/'index.html').write_text(page)
(P/'scripts').mkdir(exist_ok=True)
for n in ['so101_postgrasp_fork.py','so101_postgrasp_image_probe.py','so101_postgrasp_report.py']:shutil.copy2('/tmp/'+n,P/'scripts'/n)
link=P.parent/'wrist_refine_color_guarded_20261112'/'postgrasp_fork'
if not link.exists():link.symlink_to('../postgrasp_fork_20261113',target_is_directory=True)
print(P/'index.html')
