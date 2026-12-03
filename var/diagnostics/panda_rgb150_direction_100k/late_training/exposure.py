"""Join the final 10,000 observed conflict flags to reproducibly sampled action windows."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

out=Path(__file__).resolve().parent
run=Path("/mnt/sda1/lerobot_experiments/panda_rgb150_expert_only_100k_20261130")
config=json.loads((run/"run.json").read_text())
raw=(Path(config["dataset"])/"meta/scenarios.json").read_bytes()
assert hashlib.sha256(raw).hexdigest()==config["scenarios_sha256"]
ep=json.loads(raw)
for i,e in enumerate(ep):
    assert e['seed']==i//2 and e['task']==("slot","stack")[i%2] and e['frames']==1128
    assert [(v['color'],v['phases']) for v in e['placements']]==[(v['color'],v['phases']) for v in ep[0]['placements']]
with (run/"step_metrics.csv").open() as f:
    rows=[r for r in csv.DictReader(f) if 90000<int(r['step'])<=100000]
steps=np.array([int(r['step']) for r in rows])
assert np.array_equal(steps,np.arange(90001,100001))
conf=np.array([int(r['conflict']) for r in rows],dtype=bool)
assert np.array_equal(conf,np.array([float(r['dot'])<0 for r in rows])) and conf.sum()==1864
scenes=[];frames=[]
for s in steps:
    rng=np.random.default_rng([config['seed'],int(s)])
    scenes.append(rng.integers(75,size=12))
    frames.append(rng.integers(1128,size=12))
frames=np.array(frames)
ranges={}
for i,v in enumerate(ep[0]['placements']):
    color=v['color']
    phase=v['phases']
    for label,l,r in [('pickup','approach','lift'),('transport','lift','place'),('place','place','release_rise'),('release_return','release_rise',None)]:
        a=phase[l];b=phase[r] if r else (ep[0]['placements'][i+1]['phases']['approach'] if i<2 else 1128)
        ranges[color+'_'+label]=[(a,b)]
for stage in ('pickup','transport','place','release_return'):
    ranges['all_'+stage]=sum((ranges[color+'_'+stage] for color in ['red','yellow','green']),[])
groups=[];log={}
for region,spans in ranges.items():
    for definition in ('overlap','start','full'):
        mask=np.zeros_like(frames,dtype=bool)
        for lo,hi in spans:
            if definition=='overlap':
                mask|=(frames<hi)&(frames+49>=lo)
            elif definition=='start':
                mask|=(frames>=lo)&(frames<hi)
            else:
                mask|=(frames>=lo)&(frames+49<hi)
        counts=mask.sum(axis=1)
        log[region+'_'+definition]=counts
        for label,select in [('0',counts==0),('1+',counts>=1),('1',counts==1),('2',counts==2),('3+',counts>=3)]:
            n=int(select.sum());negative=int(conf[select].sum())
            if n:groups.append(dict(phase=region,window=definition,paired_samples=label,updates=n,negative=negative,percent=round(100*negative/n,3)))
with (out/'conflict_by_exposure.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(groups[0]))
    w.writeheader();w.writerows(groups)
with (out/'training_steps.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['step','negative','scene_ids','start_frames',*log])
    for i,s in enumerate(steps):
        w.writerow([s,int(conf[i]),' '.join(map(str,scenes[i])),' '.join(map(str,frames[i])),*[c[i] for c in log.values()]])
for row in groups:
    if row['window']=='overlap' and row['paired_samples'] in ('0','1+'):
        print(*row.values())
