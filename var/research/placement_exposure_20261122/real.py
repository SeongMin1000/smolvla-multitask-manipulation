from pathlib import Path
import json,glob
import numpy as np,pandas as pd,pyarrow.dataset as ds
out=Path(__file__).resolve().parent
root=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017')
dataset=ds.dataset(root/'data',format='parquet')
d=dataset.to_table(columns=['episode_index','frame_index','task_index','action','observation.state']).to_pandas()
hist=json.load(open(root/'meta/episode_interventions.json'))
cycles=pd.read_csv(out.parent/'575_demo_placement_audit_20261122/all_cycles.csv')
rows=[];details=[]
def first3(mask):
 hits=np.flatnonzero(mask[:-2]&mask[1:-1]&mask[2:])
 return int(hits[0]) if len(hits) else None
for ep,p in d.groupby('episode_index'):
 p=p.sort_values('frame_index');n=len(p);t=p.task_index.unique();assert len(t)==1 and np.array_equal(p.frame_index,np.arange(n))
 a,s=[np.stack(p[k])[:,5] for k in ('action','observation.state')]
 group= next(label for stop,label in [(353,'clean1'),(575,'clean2'),(625,'grasp_recovery'),(745,'placement1'),(865,'placement2')] if ep<stop)
 assert int(t[0])==int(group in ('clean2','placement2'))
 count=count_delayed=0
 if group=='clean1':
  for r in cycles[cycles.episode==ep].itertuples():
   lo,hi=int(r.close),int(r.release)
   first=first3((a[lo:hi+1]<=25)&(s[lo:hi+1]>=12)&(s[lo:hi+1]<=32))
   start=lo+first if first is not None else min(hi,lo+20)
   count+=hi-start+1
   count_delayed+=max(0,hi-lo-20+1)
   details.append((ep,r.color,start,hi,first is None))
 elif group=='placement1':
  start=first3((a<=25)&(s>=12)&(s<=32))
  assert start is not None
  held=np.median(s[start+4:start+12]);gate=start+12
  release=first3(a[gate:]>=max(held+3,26));assert release is not None
  hi=gate+release
  count+=hi-start+1; count_delayed+=max(0,hi-start-20+1)
  details.append((ep,'single',start,hi,False))
 # The50 extra Task1 grasp-recovery clips are retained in denominator. We report an upper bound for them separately.
 rows.append(dict(episode=ep,source=group,task=int(t[0])+1,frames=n,placement=count,delayed=count_delayed))
r=pd.DataFrame(rows);r.to_csv(out/'real_episodes.csv',index=False)
pd.DataFrame(details,columns=['episode','color','start','end_inclusive','fallback_start']).to_csv(out/'real_segments.csv',index=False)
print(r.groupby('source').agg({'episode':'size','frames':'sum','placement':'sum','delayed':'sum'}))
for name,g in [('575',r[r.episode<575]),('865',r)]:
 print(name,len(g),g.frames.sum(),g.placement.sum(),100*g.placement.sum()/g.frames.sum(),g[g.task==1].frames.sum(),100*g.placement.sum()/g[g.task==1].frames.sum(),100*g.delayed.sum()/g.frames.sum())
print('fallback',sum(x[-1] for x in details))
