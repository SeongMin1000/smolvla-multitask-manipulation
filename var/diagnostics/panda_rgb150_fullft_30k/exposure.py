"""Recover exact training batch frames from the paired sampler, measuring conditional conflict rates."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
run=Path('/mnt/sda1/lerobot_experiments/panda_rgb150_full_ft_100k_20261201')
spec=json.loads((run/'run.json').read_text())
raw=(Path(spec['dataset'])/'meta/scenarios.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()==spec['scenarios_sha256']
scenes=json.loads(raw)
phases=[(p['color'],p['phases']) for p in scenes[0]['placements']]
assert all([(p['color'],p['phases']) for p in s['placements']]==phases for s in scenes)
df=pd.read_csv(run/'step_metrics.csv',nrows=30000)
frames=np.empty((len(df),12),dtype=int)
for i,s in enumerate(df.step):
    r=np.random.default_rng([spec['seed'],s]);r.integers(75,size=12)
    frames[i]=r.integers(1128,size=12)
rows=[]
for i,(color,p) in enumerate(phases):
    for suffix,lo,hi in [('grasp',p['descend_grasp'],p['lift']),('place',p['place'],p['release_rise'])]:
        count=((frames<hi)&(frames+49>=lo)).sum(axis=1)
        for a,b in [(0,30000),(0,10000),(10000,20000),(20000,30000)]:
            for group in ['all','action','vision','language','vlm']:
                for label,mask in [('none',count==0),('any',count>0)]:
                    v=df[(df.step>a)&(df.step<=b)&mask][group+'_conflict']
                    rows.append(dict(start=a+1,end=b,color=color,phase=suffix,module=group,exposure=label,
                                     updates=len(v),negative=int(v.sum()),percent=100*v.mean()))
data=pd.DataFrame(rows);data.to_csv(out/'training_exposure.csv',index=False)
print(data.query("start==1 and end==30000 and module=='all'").pivot(index=['color','phase'],columns='exposure',values='percent').round(2))
