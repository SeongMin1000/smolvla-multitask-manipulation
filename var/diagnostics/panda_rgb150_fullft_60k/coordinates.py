"""Placement errors at first qualifying opening, paired by layout and color."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'panda_rgb150_direction_50k'))
from analyze import collect,COLORS,TASKS
run=Path('/mnt/sda1/lerobot_experiments/panda_rgb150_full_ft_100k_20261201/heldout')
rows=[]
for ck in (30000,60000):
 for seed in range(126,156):
  for task in TASKS:
   f=run/f'{ck:06d}'/f'{seed}-{task}.npz'
   m,es=collect(f)
   assert (m['seed'],m['task'],m['checkpoint'])==(seed,task,ck)
   with np.load(f) as z:
    xy=(z['pos'][:,:,:2]-np.array(m['center']))*1000
   for i,col in enumerate(COLORS):
    hits=sorted([e for e in es if e['color']==col and e['stage']=='opening'],key=lambda e:e['step'])
    if not hits: continue
    e=hits[0];t=e['step']-1
    goal=np.array([0.,(i-1)*80 if task=='slot' else 0.])
    lateral=xy[t,i,1]-goal[1]
    assert abs(lateral-e['lateral_error_mm'])<=.0051
    assert np.isfinite(xy).all()
    local=xy[t,i]-(xy[t,i-1] if task=='stack' and i else goal)
    final=xy[-1,i]-(xy[-1,i-1] if task=='stack' and i else goal)
    rows.append(dict(ck=ck,task=task,seed=seed,color=col,open_step=t+1,correct_order=m['lifted'][:i+1]==list(COLORS[:i+1]),
                     target_y=goal[1],open_board_y=xy[t,i,1],board_error_y=lateral,
                     dx=local[0],dy=local[1],dist=np.linalg.norm(local),
                     final_dx=final[0],final_dy=final[1],final_dist=np.linalg.norm(final),
                     final_board_error_y=xy[-1,i,1]-goal[1],wrong_region=e['wrong_region'],success=m['success']))
raw=pd.DataFrame(rows)
raw.to_csv(out/'opening_coordinates.csv',index=False,float_format='%.5f')
v=raw[raw.correct_order].copy()
key=['task','color','seed']
both=v[v.ck==30000].merge(v[v.ck==60000],on=key,suffixes=('_30','_60'),validate='one_to_one')
both['delta_y']=both.board_error_y_60-both.board_error_y_30
both.to_csv(out/'matched_layouts.csv',index=False,float_format='%.5f')
for t in TASKS:
 for c in COLORS:
  a=v[(v.task==t)&(v.color==c)&(v.ck==60000)]
  b=both[(both.task==t)&(both.color==c)]
  print(t,c,'n',len(a),'6k_y, dx,dy,xy,final_y',*(round(a[k].median(),2) for k in ['board_error_y','dx','dy','dist','final_board_error_y']),
        'paired n/30/60/delta',len(b),*(round(b[k].median(),2) for k in ['board_error_y_30','board_error_y_60','delta_y']),
        'right', (a.board_error_y>0).sum(),'wrong',a[a.wrong_region].seed.to_list(),
        'final paired',*(round(b[k].median(),2) for k in ['final_board_error_y_30','final_board_error_y_60']),
        'final delta', round((b.final_board_error_y_60-b.final_board_error_y_30).median(),2),
        'paired shift right',(b.delta_y>0).sum())
print('excluded order wrong',raw.query('ck==60000 and not correct_order and wrong_region')[key].values.tolist())
ref=pd.read_csv(out.parent/'panda_rgb150_fullft_30k/same_layout_demo.csv')
cmp=both.query("task=='slot'").merge(ref[key+['demo_opening_y']],on=key,validate='one_to_one')
assert len(cmp)==len(both.query("task=='slot'"))
for c,d in cmp.groupby('color'):
 print('demo-paired',c,len(d),*[round((d[k]-d.demo_opening_y).median(),2) for k in ('open_board_y_30','open_board_y_60')])
