from pathlib import Path
import json
P=Path('var/sim/real_sim_compare_20261114');E=Path('var/sim/expanded_scenes_20261114');p=P/'index.html';original=p.read_text();backup=P/'index_before_expansion.html'
if not backup.exists():backup.write_text(original)
s=backup.read_text();episodes=[365,389,411,435,459,483,507,531]
s=s.replace('<option value="353">353번</option>','<option value="353">353번</option>'+''.join(f'<option value="{ep}">{ep}번 · 추가</option>' for ep in episodes))
s=s.replace('<p id="explain"></p>','''<p id="explain"></p><p id="phases"></p><details><summary>10장면 구성과 비교 한계</summary><p>추가 8장면은 365·389·411·435·459·483·507·531번입니다. 모두 Task2, 시작부터 35초입니다. 추가 장면은 353번의 카메라·관절·물리 설정을 공통으로 고정하고 실제 시작 관절값과 영상에서 추정한 블록 배치를 사용했습니다. 기존 353·372번은 이전의 장면별 카메라 보정을 유지합니다. 추가 장면의 모델 실행은 시드 1030 한 번씩입니다.</p><p>블록의 3차원 위치는 영상 추정값이므로 오차가 남습니다. 놓기는 블록 중심이 목표 내부에서 안정된 조건, 벗어나기는 놓은 높이보다 집게가 8cm 상승하고 블록과 10cm 이상 떨어진 조건입니다. 정확한 observe 자세 복귀나 5단 적층 성공을 뜻하지 않습니다. 시간은 자동 판정이며 영상으로 함께 확인하세요.</p><a href="../expanded_scenes/initial_contactsheet.jpg" target="_blank">추가 8장면 초기 실제 / 시뮬 배치 보기</a> · <a href="../expanded_scenes/protocol.json">추가 장면 설정</a></details>''')
s=s.replace("let ep=$('episode').value,cam=$('camera').value,mode=$('mode').value,seed=$('seed').value;", "let ep=$('episode').value,cam=$('camera').value,mode=$('mode').value;let added=!['353','372'].includes(ep);$('seed').options[1].disabled=added;if(added)$('seed').value='1030';let seed=$('seed').value;")
needle="try{await Promise.all(names.map"
s=s.replace(needle,"""if(added)urls={real:`../expanded_scenes/ep${ep}_real_${cam}.mp4`,current:mode==='replay'?`../expanded_scenes/ep${ep}_replay_current.mp4`:`../expanded_scenes/ep${ep}_initial_current_s1030.mp4`,cumulative:mode==='replay'?`../expanded_scenes/ep${ep}_replay_cumulative.mp4`:`../expanded_scenes/ep${ep}_initial_cumulative_s1030.mp4`};
$('phases').textContent='';fetch('phase_results.json').then(r=>r.json()).then(rows=>{if(token!==generation)return;let selected=rows.filter(r=>String(r.episode)===ep&&r.kind===mode&&(mode==='replay'||String(r.seed)===seed));$('phases').textContent=selected.map(r=>{return (r.condition==='current'?'현재':'누적 후보')+' : '+[['빨강 파지','red_grasp_s'],['목표에 놓기','red_placed_s'],['벗어나기','clearance_s'],['노랑 접근','yellow_approach_s'],['노랑 들기','yellow_bilateral_lift_s']].map(([n,k])=>n+' '+(r[k]==null?'35초 내 미확인':r[k].toFixed(1)+'초')).join(' → ')}).join(' / ')}).catch(()=>{});
try{await Promise.all(names.map""")
p.write_text(s)
old=json.load(open('var/sim/cumulative_bundle_20261114/results.json'));rows=[dict(r,kind='model') for r in old if r['start']=='initial'];rows+=json.load(open(E/'results.json'));(P/'phase_results.json').write_text(json.dumps(rows,indent=2))
root=Path('var/sim/wrist_refine_color_guarded_20261112');link=root/'expanded_scenes'
if not link.exists():link.symlink_to('../expanded_scenes_20261114',target_is_directory=True)
print('PAGE_UPDATED',len(rows))
