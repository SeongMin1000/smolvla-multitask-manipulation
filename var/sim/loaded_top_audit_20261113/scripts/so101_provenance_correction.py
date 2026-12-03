import json,shutil
from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq
D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017');B=Path('var/sim');m=pq.read_table(D/'meta/episodes/chunk-000/file-000.parquet',columns=['episode_index','tasks']).to_pylist();counts=Counter('Task2' if 'stack each block' in ' '.join(r['tasks']) else 'Task1' if 'designated target' in ' '.join(r['tasks']) else 'other' for r in m);selected=[r for r in m if r['episode_index'] in [20,35,51,67,83,99,353,372,400]];v={'source_metadata':str(D/'meta/episodes/chunk-000/file-000.parquet'),'episode_task_counts':dict(counts),'selected':selected,'correction':'Directory name is not a task label. Episodes20/35/51/67/83/99 are Task1;353/372/400 Task2. Prior bidirectional timing sample is Task1 auxiliary data, not Task2 latency evidence.'}
for folder in ['loaded_top_audit_20261113','jaw_timing_audit_20261113','unloaded_jaw_audit_20261113']:(B/folder/'task_provenance.json').write_text(json.dumps(v,ensure_ascii=False,indent=2))
# Correct both generators and generated reports; no regeneration of numerical results needed.
for folder,filename in [('jaw_timing_audit_20261113','so101_jaw_timing_report.py'),('unloaded_jaw_audit_20261113','so101_unloaded_report.py')]:
 for p in [B/folder/'index.html',B/folder/'scripts'/filename,Path('/tmp')/filename]:
  if not p.exists():continue
  s=p.read_text();s=s.replace('원래865 Task2 데이터932,830프레임/575에피소드 검색.','Task1·Task2가 섞인 로컬 자료932,830프레임/575에피소드 검색.');s=s.replace('기존865 Task2 데이터에서6개 에피소드의','Task1·Task2가 함께 있는 로컬 자료에서6개 에피소드의')
  if p.suffix=='.html':
   note='<p style="background:#ffd9d9;padding:16px"><b>자료 구분 정정:</b>메타데이터상20·35·51·67·83·99는 Task1,353·372·400은 Task2다. 이전 폴더명에 따른 Task2 표기는 잘못이었다. 열기·닫기 양방향 시차 결과는 Task1 보조 자료이며 Task2의 공통 지연값으로 전용할 수 없다. <a href="task_provenance.json">확인 메타데이터</a></p>'
   s=s.replace('</h1>','</h1>'+note,1)
  p.write_text(s)
# Make correction durable for future reruns of timing report.
p=B/'jaw_timing_audit_20261113/validation.json';d=json.loads(p.read_text());d['task_provenance']=v;d['limits']='Bidirectional sample is Task1 only. Do not transfer apparent lag to Task2.';p.write_text(json.dumps(d,ensure_ascii=False,indent=2))
p=B/'loaded_top_audit_20261113/decision.json';d=json.loads(p.read_text());d['task_provenance']=v;p.write_text(json.dumps(d,ensure_ascii=False,indent=2))
p=B/'loaded_top_audit_20261113/index.html';s=p.read_text();s=s.replace('<h1>파지 후 상태값 변화: Top에서도 확인할 수 있는가?</h1>','<h1>파지 후 상태값 변화: Top에서도 확인할 수 있는가?</h1><p><b>태스크 구분:</b>20번은 Task1 보조 시연,353·372·400번은 Task2 시연이다. 폴더명 대신 에피소드 메타데이터로 확인했다. 앞선 시차 검사35·51·67·83·99도 Task1이어서 Task2 지연값으로 사용할 수 없다. <a href="task_provenance.json">메타데이터</a></p>');s=s.replace('<h2>시연 20,','<h2>Task1 보조 시연 20,').replace('<h2>시연 400,','<h2>Task2 시연 400,');p.write_text(s)
shutil.copy2(__file__,B/'loaded_top_audit_20261113/scripts'/Path(__file__).name);print(json.dumps(v,ensure_ascii=False,indent=2))
