"""Check within-descent reversals after a slot-bound block has already crossed into its assigned region."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'panda_rgb150_direction_50k'))
from analyze import COLORS,intervals
p=Path('/mnt/sda1/lerobot_experiments/panda_rgb150_full_ft_100k_20261201/heldout/030000')
meta=pd.read_csv(out/'opening_and_final.csv')
events=pd.read_csv(out/'events.csv').sort_values('step').drop_duplicates(['task','seed','color','stage'])
rows=[]
for _,r in events.query("stage=='opening' and color!='yellow'").iterrows():
    tr=np.load(p/f'{r.seed}-{r.task}.npz');m=json.loads(str(tr['meta']));i=COLORS.index(r.color)
    t=int(r.step)-1
    pos=(tr['pos'][:,i]-np.r_[m['center'],m['table_z']+m['half'][2]])*1000
    bouts=[]
    for a,b in intervals(tr['contact'][:,i]):
        if bouts and a-bouts[-1][1]<5:bouts[-1]=(bouts[-1][0],b)
        else:bouts.append((a,b))
    a,b=next((a,b) for a,b in bouts if a<=t<b)
    f=np.arange(a,t+1)
    keep=(abs(pos[f,0])<=70)&(np.maximum.accumulate(pos[f,2])-pos[f,2]>=20)&tr['contact'][f,i]
    s=(1 if i==2 else -1)*pos[f[keep],1]
    if not len(s):continue
    d=s[np.argmax(s>=40):] if any(s>=40) else np.array([])
    rev=float(np.max(np.maximum.accumulate(d)-d)) if len(d) else np.nan
    rows.append(dict(task=r.task,seed=r.seed,color=r.color,stage=r.stage,approach_max_toward_slot=s.max(),reversal=rev,
                     crossed_back_into_center=bool(np.any(d<40)),opening_toward_slot=s[-1]))
df=pd.DataFrame(rows).merge(meta[['task','seed','color','correct_order']],on=['task','seed','color'],validate='one_to_one')
df.to_csv(out/'late_paths.csv',index=False)
for (t,c),f in df.query('correct_order').groupby(['task','color']):
    print(t,c,len(f),'ever >=40',f.reversal.notna().sum(),'reversal >=20',sum(f.reversal>=20),'back across boundary',sum(f.crossed_back_into_center),'largest reverse',f.reversal.max(),'max excursion',f.approach_max_toward_slot.max())
