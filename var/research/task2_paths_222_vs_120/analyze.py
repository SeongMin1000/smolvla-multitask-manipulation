from pathlib import Path
import json,sys,subprocess,hashlib
import numpy as np,pandas as pd,pyarrow.dataset as ds
out=Path(__file__).resolve().parent
sys.path.insert(0,str(Path('project/scripts/tools').resolve()))
from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_transport_direction import JOINTS,release_frame,COLORS
data=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017')
geometry=json.load(open('outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation/validation.json'))
fk=URDFFK(geometry['urdf']);fk.validate()
assert hashlib.sha256(Path(geometry['urdf']).read_bytes()).hexdigest()==geometry['urdf_sha256']
poses=json.loads(subprocess.check_output(['git','show','71c125aa3:project/config/runtime.json']))['poses']
hover,observe=[np.array([poses[key][j] for j in JOINTS]) for key in ['stack_hover','observe']]
prev=out.parent/'575_demo_placement_audit_20261122'
prior=pd.read_csv(prev/'all_cycles.csv');prior=prior[prior.task==2].set_index('episode')
df=ds.dataset(data/'data',format='parquet').to_table(columns=['episode_index','frame_index','task_index','observation.state','action']).to_pandas()
assert len(df)==982236
n=np.array(geometry['table_plane_normal']);b=np.array([1.,0.,0.]);b-=n*b.dot(n);b/=np.linalg.norm(b);axes=np.stack([b,np.cross(n,b),n],1)
meta=[];data_by={};sources={}
for ep,t in df.groupby('episode_index'):
 if ep>=575 and ep<745:continue
 t=t.sort_values('frame_index');assert np.array_equal(t.frame_index,np.arange(len(t)))
 a,s=[np.stack(t[k]) for k in ['action','observation.state']]
 data_by[ep]=(a,s)
 if ep<353:continue
 assert (t.task_index==1).all()
 if ep<575:
  ranges=[(r.color,int(r.close),int(r.end)) for r in prior.loc[[ep]].itertuples()]
 else:
  color=next(c for lim,c in [(785,'Red'),(805,'Yellow'),(825,'Wood'),(845,'Green'),(865,'Blue')] if ep<lim)
  ranges=[(color,0,len(a))]
 for c,lo,hi in ranges:
  errs=np.sqrt(np.mean((a[lo:hi,:5]-hover)**2,axis=1))
  exact=np.flatnonzero(errs<1e-5);assert len(exact)
  h=int(lo+exact[0]);r=release_frame(a,h,hi,observe);assert r is not None and r>h,(ep,c,h,r)
  # Detect physical departure separately for duration; held frames remain part of the common hover-to-open trace.
  meta.append(dict(ep=ep,color=c,source='old' if ep<575 else 'added',hover=h,opening=r,clip_end=hi-1,err=errs.min()))
meta=pd.DataFrame(meta);assert len(meta)==1230
t1=pd.read_csv(prev/'all_cycles.csv').query('task==1')
sensitivity=[];main=None;curves=[]
for off,signal,delta in [(0,'state',0),(-.02,'state',0),(.02,'state',0),(0,'action',0),(0,'state',-5),(0,'state',5)]:
 idx=int(signal=='state');slots={}
 for c,g in t1.groupby('color'):
  joints=[data_by[r.episode][idx][int(r.release)] for r in g.itertuples()]
  slots[c]=np.median(fk.points(joints,off)@axes*1000,axis=0)[:2]
 chunks=[];ends={c:[] for c in COLORS}
 for r in meta.itertuples():
  a=data_by[r.ep][idx];rel=max(r.hover+1,min(r.clip_end,r.opening+delta))
  p=fk.points(a[r.hover:rel+1],off)@axes*1000
  chunks.append(p)
  if r.source=='old':ends[r.color].append(p[-1,:2])
 refs={c:np.median(v,axis=0) for c,v in ends.items()}
 rows=[]
 for r,p in zip(meta.itertuples(),chunks):
  center=refs[r.color];axis=slots[r.color]-center;axis/=np.linalg.norm(axis)
  final=p[-1];net=final-p[0];z=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(p[:,2],2,mode='edge'),5),axis=1)
  ix=np.flatnonzero(z[:-1]>=z[-1]+20)
  late=(final-p[ix[-1]])[:2] if len(ix) else np.full(2,np.nan)
  rows.append(dict(ep=r.ep,color=r.color,source=r.source,h=r.hover,r=r.opening,
   endx=final[0],endy=final[1],endz=final[2],hover_z=p[0,2],hover_slot=(p[0,:2]-center)@axis,end_slot=(final[:2]-center)@axis,hover_to_open_slot=net[:2]@axis,
   planar=np.linalg.norm(net[:2]),drop=-net[2],last20_slot=late@axis,last20_xy=np.linalg.norm(late),duration=(len(p)-1)/30,
   release_distance_to_old=np.linalg.norm(final[:2]-center),late_start_slot=(final[:2]-late-center)@axis))
  if off==0 and signal=='state' and delta==0:
   q=p[np.linspace(0,len(p)-1,81).round().astype(int)]
   curves.append(np.column_stack(((q[:,:2]-center)@axis,q[:,2]-final[2])))
 d=pd.DataFrame(rows); g=d.groupby(['color','source']).median(numeric_only=True);diff=g.xs('added',level='source')-g.xs('old',level='source')
 for c in COLORS:sensitivity.append(dict(color=c,offset=off,signal=signal,opening_delta=delta,**diff.loc[c,['end_slot','last20_slot','hover_to_open_slot','drop']].to_dict()))
 if off==0 and signal=='state' and delta==0: main=d.copy()
main.to_csv(out/'cycles.csv',index=False);meta.to_csv(out/'events.csv',index=False);pd.DataFrame(sensitivity).to_csv(out/'sensitivity.csv',index=False);np.save(out/'curves.npy',curves)
g=main.groupby(['color','source'])
res=g[['hover_slot','end_slot','hover_to_open_slot','drop','duration','last20_slot','last20_xy','endz','release_distance_to_old']].median()
res['n']=g.size();res['valid20']=g.last20_slot.count();res['over10']=g.last20_slot.apply(lambda v:(v>=10).sum());res['over20']=g.last20_slot.apply(lambda v:(v>=20).sum())
res.to_csv(out/'summary.csv');print(res.round(1).to_string())
print('sensitivity extents');print(pd.DataFrame(sensitivity).groupby('color')[['end_slot','last20_slot']].agg(['min','max']).round(1))
