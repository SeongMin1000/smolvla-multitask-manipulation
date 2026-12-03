import json,subprocess,hashlib
from pathlib import Path
P=Path('var/sim/cumulative_bundle_20261114');rs=json.loads((P/'results.json').read_text())
fmt=lambda v:'—' if v is None else f'{v:.2f}'
body='''<!doctype html><meta charset="utf-8"><title>누적 보정 조합 비교</title><style>body{font:16px system-ui;background:#151923;color:#eee;margin:24px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px;border:1px solid #555;text-align:left}p{max-width:1150px;line-height:1.65}.grid{display:grid;grid-template-columns:1fr 1fr;gap:15px}video,img{width:100%}select,button{font-size:16px;padding:9px;margin:6px}small{color:#bbc}a{color:#aaf}.wrap{overflow:auto}</style><h1>기존 설정 vs 누적 보정 조합</h1><p>현재 기준: 11월 13일 관절·접촉면·에피소드별 카메라·손목 색감 보정 묶음. 누적 조합: 같은 설정에 이전 집게 UV 표면 패턴과 빨강 재질을 동시에 적용. 새로운 학습이나 보정값 재탐색은 하지 않았습니다. 이전에 파지를 망가뜨렸던 설정은 포함하지 않았습니다.</p><p>865 Task2 / 에피소드 353·372 / 난수 시드1030·1031 / 청크50 latest-only / 80% 소비 시 갱신 / 응답 지연120ms 가정. 시작 자세 검사35초 및 자연스러운 빨강 놓기 직후 검사20초. 각 쌍의 초기 전체 물리 상태 동일. 모터·충돌·카메라 배열과 동일 명령100스텝 관절 궤적 일치 확인. 외관 변경으로 Top·Wrist 영상 모두 달라질 수 있습니다. 실물 검증 및 5단 적층 성공률 평가가 아닙니다.</p><p>파지: 양쪽 집게 접촉+빨강 중심 높이3.5cm 초과5프레임. 놓기: 파지 후 목표 내부에 블록 중심이 있고, 바닥 접촉·집게 접촉 없음·열기 명령·정지 조건15프레임. 복귀 이탈: 놓기 이후 집게 중심8cm 상승+빨강과10cm 이상 이격10프레임(정확한 observe 자세 도달을 뜻하지 않음). 노랑 접근: XY4cm/높이차6cm 이내10프레임. 노랑 파지: 양쪽 집게 접촉+중심높이3.5cm 초과10프레임. — 는 제한시간 내 미달입니다.</p><h2>전체 영상 비교</h2><select id="pick" onchange="loadPair()">'''
for start in ['postrelease','initial']:
 for ep in [353,372]:
  for seed in [1030,1031]:
   title=f'{ep} / '+('놓기 직후20초' if start=='postrelease' else '시작 자세35초')+f' / seed {seed}'
   body+=f'<option value="ep{ep}_{start}|{seed}">{title}</option>'
body+='''</select><button onclick="playBoth()">처음부터 동시 재생</button><button onclick="document.querySelectorAll('video').forEach(v=>v.pause())">모두 일시정지</button><div class="grid"><div><h3>현재 설정</h3><video id="current" controls muted preload="metadata"></video><img id="currentImage"></div><div><h3>누적 보정 조합</h3><video id="cumulative" controls muted preload="metadata"></video><img id="cumulativeImage"></div></div><small>각 영상 왼쪽 Top, 오른쪽 Wrist. 아래 이미지는 첫 손목 입력입니다.</small>'''
for start in ['postrelease','initial']:
 body+='<h2>'+('놓기 직후부터' if start=='postrelease' else '시작 자세부터')+'</h2><div class="wrap"><table><tr><th>장면</th><th>시드</th><th>설정</th><th>빨강 파지(s)</th><th>빨강 놓기(s)</th><th>집게 이탈(s)</th><th>노랑 접근(s)</th><th>노랑 파지·들림(s)</th><th>빨강 재파지(s)</th></tr>'
 for r in rs:
  if r['start']!=start:continue
  body+=f'<tr><td>{r["episode"]}</td><td>{r["seed"]}</td><td>{"현재" if r["condition"]=="current" else "누적 조합"}</td>'+''.join(f'<td>{fmt(r[k])}</td>' for k in ['red_grasp_s','red_placed_s','clearance_s','yellow_approach_s','yellow_bilateral_lift_s','red_regrasp_s'])+'</tr>'
 body+='</table></div>'
body+='''<p><a href="protocol.json">실험 조건</a> · <a href="results.json">결과 원본</a> · <a href="compatibility.json">보정 호환성 검사</a> · <a href="initial_state_checks.json">초기 상태 해시</a></p><script>function loadPair(){let [prefix,seed]=document.getElementById('pick').value.split('|');for(let mode of ['current','cumulative']){let stem=prefix+'_'+mode+'_s'+seed;let v=document.getElementById(mode);v.pause();v.src=stem+'.mp4';document.getElementById(mode+'Image').src=stem+'_wrist_start.png'}}function playBoth(){document.querySelectorAll('video').forEach(v=>{v.currentTime=0;v.play()})}loadPair()</script>'''
(P/'index.html').write_text(body)
