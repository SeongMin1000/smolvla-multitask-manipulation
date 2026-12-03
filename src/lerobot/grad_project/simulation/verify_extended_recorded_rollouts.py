from pathlib import Path
import json,subprocess
P=Path('var/sim/extended90_20261114');episodes=[353,372,365,389,411,435,459,483,507,531];rows=[];checks=[]
for i in [0,1]:rows+=json.load(open(P/f'results_worker{i}.json'))
assert len(rows)==20
for r in rows:
 ep=r['episode'];mode=r['condition'];stem=f'ep{ep}_initial_{mode}_s1030';p=P/(stem+'.mp4')
 d=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames,duration','-of','json',str(p)]))['streams'][0]
 assert int(d['nb_frames'])==900 and abs(float(d['duration'])-90)<.05,(stem,d)
 assert (d['width'],d['height'])==(1280,480)
 subprocess.run(['ffmpeg','-v','error','-i',str(p),'-f','null','-'],check=True)
 trace=json.load(open(P/(stem+'_trace.json')));assert len(trace)==2700
 assert r['prefix_max_state_error']==0 and r['prefix_max_block_error_m']==0
 req=json.load(open(P/(stem+'_requests.json')));assert any(not q['cached_prefix'] for q in req)
 checks.append({'video':p.name,**d,'prefix_exact':True,'trace_ticks':len(trace)})
for r in json.load(open(P/'reference_provenance.json')):
 p=P/f"ep{r['episode']}_real_{r['camera']}.mp4"
 d=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,duration','-of','json',str(p)]))['streams'][0]
 assert int(d['nb_frames'])==r['display_frames'],(p,d,r)
(P/'results.json').write_text(json.dumps(rows,indent=2));(P/'verification.json').write_text(json.dumps(checks,indent=2))
for mode in ['current','cumulative']:
 rr=[r for r in rows if r['condition']==mode]
 print(mode,{k:[sum(r['metrics_35s'][k] is not None for r in rr),sum(r[k] is not None for r in rr)] for k in ['red_grasp_s','red_placed_s','clearance_s','yellow_approach_s','yellow_bilateral_lift_s']})
 for r in rr: print(r['episode'],[r[k+'_lift_anytime_s'] for k in ['red','yellow','wood','green','blue']])
print('VERIFIED20x90seconds+20actualreferences')
