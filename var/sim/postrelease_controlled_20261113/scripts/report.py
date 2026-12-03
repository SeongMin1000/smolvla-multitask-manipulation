import json,html
from pathlib import Path
p=Path('var/sim/postrelease_controlled_20261113')
r=json.loads((p/'results.json').read_text());forks=json.loads((p/'forks.json').read_text())
labels={'expert':'시연 명령 재생','current':'현재 손목 보정','raw_wrist':'손목 색감 보정 OFF','previous_camera':'이전 손목 각도·화각'}
fmt=lambda v:'—' if v is None else f'{v:.2f}'
body='''<!doctype html><meta charset="utf-8"><title>놓기 후 복귀 비교</title><style>body{font:16px system-ui;background:#151923;color:#eee;margin:24px}table{border-collapse:collapse;width:100%}td,th{padding:10px;border:1px solid #555;text-align:left}p{max-width:1100px;line-height:1.6}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}video,img{width:100%}button{padding:12px;margin:8px}small{color:#bbc}a{color:#aaf}</style><h1>Task2: 빨강 놓은 뒤 복귀·노랑 접근</h1><p>865 고정 모델 / 353·372번 / 조건별 동일 물리 상태 / seed 1030 / 20초 / 청크 50, latest-only / 80% 소비 후 갱신 / 응답 지연 120ms 가정. 실제 시연 명령을 처음부터 재생해 빨강을 놓고 집게 접촉이 해제된 상태를 저장한 뒤 시작했습니다. 블록을 강제로 배치하거나 복귀 명령을 추가하지 않았습니다.</p><p>현재: 손목 색감 보정 ON. 색감 OFF: 원본 렌더 RGB. 이전 각도·화각: 이전 카메라의 위치·회전·화각만 적용하고 색감 보정 ON. Top·로봇 관절 변환·접촉·초기 물리 상태는 동일합니다. 시연 명령 재생은 경로 실행 가능성을 보는 참고 조건입니다.</p><p><b>측정 기준:</b> 이탈 = 시작보다 집게 중심 8cm 상승 및 빨강에서 10cm 이상 떨어진 상태 10프레임. 정확한 observe 자세 도달을 뜻하지 않습니다. 노랑 접근 = 집게 중심과 노랑의 XY 거리 4cm 미만, 높이 차이 6cm 미만을 10프레임 유지. 재파지 = 빨강 양쪽 집게 접촉 + 중심 높이 3.5cm 초과를 5프레임. 재접촉과 재파지는 별도입니다. — 는 20초 내 미달입니다. 시뮬 진단 결과이며 실물 성능 또는 5단 적층 성공률이 아닙니다.</p>'''
for ep in [353,372]:
 f=next(x for x in forks if x['episode']==ep);body+=f'<h2>에피소드 {ep} — 시연 명령 {f["after_frame"]} 프레임 실행 후</h2><table><tr><th>조건</th><th>집게 이탈(s)</th><th>노랑 접근(s)</th><th>빨강 재접촉(s)</th><th>빨강 재파지·들림(s)</th><th>빨강 최대 XY 이동(mm)</th></tr>'
 for x in r:
  if x['episode']!=ep:continue
  body+=f'<tr><td>{labels[x["condition"]]}</td>'+''.join(f'<td>{fmt(x[k])}</td>' for k in ['clearance_s','yellow_approach_s','red_recontact_s','red_regrasp_lift_s','max_red_xy_displacement_mm'])+'</tr>'
 body+=f'</table><button onclick="sync({ep},true)">이 장면 4조건 처음부터 동시 재생</button><button onclick="sync({ep},false)">모두 일시정지</button><div class="grid">'
 for x in r:
  if x['episode']!=ep:continue
  body+=f'<div><h3>{labels[x["condition"]]}</h3><video class="ep{ep}" controls muted preload="metadata" src="{x["video"]}"></video><small>왼쪽 Top · 오른쪽 Wrist / 20초 전체</small></div>'
 body+='</div><details><summary>시작 시점 손목 입력 비교 및 실제 시연 화면</summary><div class="grid">'
 body+=f'<div>실제 시연 다음 프레임<img src="ep{ep}_f{f["after_frame"]+1}_real_wrist.png"></div>'
 for mode in ['current','raw_wrist','previous_camera']:body+=f'<div>{labels[mode]}<img src="ep{ep}_{mode}_start_wrist.png"></div>'
 body+='</div></details>'
body+='''<p><a href="protocol.json">프로토콜</a> · <a href="results.json">결과 JSON</a> · <a href="forks.json">시작 상태 및 검증 해시</a></p><script>function sync(ep,go){document.querySelectorAll('.ep'+ep).forEach(v=>{v.pause();if(go){v.currentTime=0;v.play()}})}</script>'''
(p/'index.html').write_text(body)
