import json,subprocess,hashlib
from pathlib import Path
P=Path('var/sim/cumulative_bundle_20261114');rs=json.loads((P/'results.json').read_text());assert len(rs)==16
checks=[]
for r in rs:
 f=P/r['video'];stem=f.stem;probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration:stream=nb_frames,width,height','-of','json',str(f)]));assert abs(float(probe['format']['duration'])-r['seconds'])<.05
 t=json.loads((P/(stem+'_trace.json')).read_text());assert len(t)==int(r['seconds']*30);checks.append({'video':f.name,'seconds':probe['format']['duration'],'steps':len(t)})
old=json.load(open('var/sim/postrelease_controlled_20261113/results.json'));reproduction=[]
for ep in [353,372]:
 a=next(x for x in old if x['episode']==ep and x['condition']=='current');b=next(x for x in rs if x['episode']==ep and x['condition']=='current' and x['start']=='postrelease' and x['seed']==1030)
 for k in ['clearance_s','yellow_approach_s']:
  assert a[k]==b[k],(ep,k,a[k],b[k])
 reproduction.append({'episode':ep,'previous_seed1030_clearance_and_yellow_approach_exact_match':True})
keys=['red_placed_s','clearance_s','yellow_approach_s','yellow_bilateral_lift_s','red_regrasp_s'];groups=[]
for start in ['postrelease','initial']:
 for mode in ['current','cumulative']:
  arr=[r for r in rs if r['start']==start and r['condition']==mode];groups.append({'start':start,'condition':mode,'n_runs':len(arr),'counts':{k:sum(r[k] is not None for r in arr) for k in keys},'clearance_and_yellow_approach_without_red_regrasp':sum(r['clearance_s'] is not None and r['yellow_approach_s'] is not None and r['red_regrasp_s'] is None for r in arr)})
(P/'summary.json').write_text(json.dumps(groups,indent=2));sources=[P/'scripts/run.py',P/'scripts/prepare.py',Path('src/lerobot/grad_project/simulation/environment.py'),Path('src/lerobot/grad_project/simulation/async_policy.py'),Path('src/lerobot/grad_project/simulation/live_policy.py'),Path('var/sim/joint_wrist_bundle_fixedmasks_20261113/wrist_response.json')]+list(P.glob('ep*/scene.xml'))+list(P.glob('ep*/config.json'))
(P/'verification.json').write_text(json.dumps({'videos':checks,'baseline_reproduction':reproduction,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'source_hashes':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}},indent=2));print(json.dumps(groups,indent=2))
