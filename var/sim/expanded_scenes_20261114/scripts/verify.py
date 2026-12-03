import json,subprocess
from pathlib import Path
P=Path('var/sim/expanded_scenes_20261114');episodes=json.load(open(P/'protocol.json'))['episodes'];checks=[]
for ep in episodes:
 names=[f'ep{ep}_real_{c}.mp4' for c in ['top','wrist']]+[f'ep{ep}_replay_{c}.mp4' for c in ['current','cumulative']]+[f'ep{ep}_initial_{c}_s1030.mp4' for c in ['current','cumulative']]
 for name in names:
  d=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames,duration','-of','json',str(P/name)]))['streams'][0]
  assert int(d['nb_frames'])==350,(name,d)
  assert abs(float(d['duration'])-35)<.05,(name,d)
  assert d['height']==480 and d['width']==(640 if '_real_' in name else 1280),(name,d)
  checks.append({'video':name,**d})
rows=json.load(open(P/'results.json'));assert len(rows)==32
for ep in episodes:
 for mode in ['current','cumulative']:
  p=P/f'ep{ep}_initial_{mode}_s1030_trace.json';tr=json.load(open(p));assert len(tr)==1050
  requests=json.load(open(P/f'ep{ep}_initial_{mode}_s1030_requests.json'));assert len(requests)>20
  assert all(len(r['chunk'])==50 for r in requests)
(P/'video_verification.json').write_text(json.dumps(checks,indent=2));print('VERIFIED',len(checks),'videos;16model traces, 1050ticks each')
for kind in ['replay','model']:
 for mode in ['current','cumulative']:
  rr=[r for r in rows if r['kind']==kind and r['condition']==mode]
  print(kind,mode,{k:sum(r[k] is not None for r in rr) for k in ['red_grasp_s','red_placed_s','clearance_s','yellow_approach_s','yellow_bilateral_lift_s']})
for r in rows:
 if r['kind']=='model':print(r['episode'],r['condition'],[r[k] for k in ['red_grasp_s','red_placed_s','clearance_s','yellow_approach_s','yellow_bilateral_lift_s']])
