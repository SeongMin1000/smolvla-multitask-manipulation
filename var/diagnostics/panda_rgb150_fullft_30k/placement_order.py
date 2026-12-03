import json
from pathlib import Path
import numpy as np
import pandas as pd

out=Path(__file__).resolve().parent
run=Path('/mnt/sda1/lerobot_experiments/panda_rgb150_full_ft_100k_20261201/heldout/030000')
e=pd.read_csv(out/'events.csv').sort_values('step').drop_duplicates(['task','seed','color','stage'])
rows=[]
for f in sorted(run.glob('*.npz')):
    d=np.load(f)
    m=json.loads(str(d['meta']))
    group=e[(e.task==m['task']) & (e.seed==m['seed']) & (e.stage=='opening')]
    for _,r in group.iterrows():
        i=['red','yellow','green'].index(r.color)
        expected=['red','yellow','green'][:i+1]
        final_y=1000*(d['pos'][-1,i,1]-m['center'][1])
        final_err=(final_y-r.target_y_mm)
        success=m['success']
        rows.append(dict(task=r.task,seed=r.seed,color=r.color,correct_order=m['lifted'][:i+1]==expected,
                         opening_y=r.y_mm,toward=r.toward_other_task_mm,success=success,
                         final_y=final_y,final_at_goal=m['final_at_goal'][i],
                         final_toward=(final_err*(1 if i==0 else -1)) if m['task']=='slot' and i!=1 else None))
d=pd.DataFrame(rows); d.to_csv(out/'opening_and_final.csv',index=False)
for c in ('red','green'):
    s=d[(d.task=='slot')&(d.color==c)]
    for name,g in [('all',s),('in_order',s[s.correct_order]),('complete',s[s.success]),('at_goal',s[s.final_at_goal])]:
        print(c,name,len(g),'open+,median',sum(g.toward>0),round(g.toward.median(),2),'final+,median',sum(g.final_toward>0),round(g.final_toward.median(),2))
    groups=d[(d.color==c)&d.correct_order].pivot(index='seed',columns='task',values='opening_y').dropna()
    sep=(groups.slot-groups['stack'])*(1 if c=='green' else -1)
    print(c,'paired separation',len(sep),sum(sep>0),round(sep.median(),2), round(sep.min(),2))
