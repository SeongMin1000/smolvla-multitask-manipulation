from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd,pyarrow.dataset as ds
root=Path.cwd();out=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'project/scripts/tools'))
from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_gradient_conflict import TASK1_EPISODE_RANGES
from analyze_smolvla_transport_direction import COLORS
geo=json.load(open('outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation/validation.json'))
assert hashlib.sha256(Path(geo['urdf']).read_bytes()).hexdigest()==geo['urdf_sha256']
fk=URDFFK(geo['urdf']);fk.validate()
normal=np.array(geo['table_plane_normal']);b1=np.array([1.,0.,0.]);b1-=normal*b1.dot(normal);b1/=np.linalg.norm(b1);axes=np.stack([b1,np.cross(normal,b1),normal],1)
prev=out.parent/'575_demo_placement_audit_20261122'
refs=pd.read_csv(prev/'all_cycles.csv').groupby(['task','color'])[['x','y']].median()
seg=pd.read_csv(out.parent/'placement_exposure_20261122/real_segments.csv')
raw=ds.dataset('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017/data',format='parquet').to_table(columns=['episode_index','frame_index','observation.state','action'],filter=(ds.field('episode_index')<353)|((ds.field('episode_index')>=625)&(ds.field('episode_index')<745))).to_pandas()
def metric(p,axis,slot):
 xy=p[:,:2];z=p[:,2];start=xy[0];end=xy[-1]
 linear=end-start;dist=np.linalg.norm(linear)
 chord=linear/max(dist,.001);perp=xy-start-((xy-start)@chord)[:,None]*chord
 spatial=np.linalg.norm(np.diff(xy,axis=0),axis=1);length=sum(spatial);s=np.r_[0,np.cumsum(spatial)]
 down=np.flatnonzero(z[:-1]>=z[-1]+20)
 shift=end-xy[down[-1]] if len(down) else np.full(2,np.nan)
 return dict(sx=start[0],sy=start[1],sz=z[0],ex=end[0],ey=end[1],ez=z[-1],chord=dist,dist_start_slot=np.linalg.norm(start-slot),net_in=linear@axis,
     length=length,bend=np.max(np.linalg.norm(perp,axis=1)),peak=z.max()-z[-1],sec=(len(p)-1)/30,
     late_xy=np.linalg.norm(shift),late_in=shift@axis,endpoint_in=(end-slot)@axis,rel_t2=np.linalg.norm(end-(slot+axis*distref)),
     late10=float(shift@axis>=10) if len(down) else np.nan)
rows=[];curves=[]
for ep,part in raw.groupby('episode_index'):
 part=part.sort_values('frame_index');state,ac=[np.stack(part[k]) for k in ['observation.state','action']]
 p=fk.points(state)@axes*1000
 for row in seg[seg.episode==ep].itertuples():
  c=row.color if ep<353 else next(c for c,(lo,hi) in TASK1_EPISODE_RANGES.items() if lo<=ep-625<=hi)
  start,end=row.start,row.end_inclusive;slot=refs.loc[1,c].to_numpy();tow=refs.loc[2,c].to_numpy()-slot;distref=np.linalg.norm(tow);axis=tow/distref
  # Identical native jaw-opening condition in both sources; use prior boundary only when the clip never meets it.
  held=np.median(state[start+4:start+12,5]);cut=max(held+3,26)
  gate=start+12;stop=min(len(p),end+16);cond=ac[gate:stop,5]>=cut
  ok=np.flatnonzero(cond[:-2]&cond[1:-1]&cond[2:])
  event=int(gate+ok[0]) if len(ok) else end
  q=p[start:event+1]; info=metric(q,axis,slot)
  rowinfo=dict(ep=ep,color=c,source='old' if ep<353 else 'new',start=start,event=event,prior_end=end,fallback=not len(ok),**info)
  for delta in [-5,5]:
   last=min(len(p)-1,max(start+1,event+delta));v=metric(p[start:last+1],axis,slot)
   for k in ['endpoint_in','late_in','late_xy']:rowinfo[k+str(delta)]=v[k]
  rows.append(rowinfo)
  curves.append(q[np.linspace(0,len(q)-1,61).round().astype(int)])
d=pd.DataFrame(rows);assert len(d)==1885
d.to_csv(out/'cycles.csv',index=False);np.save(out/'curves.npy',curves)
# Match without replacement within color using 3D grasp start distances, closest pair first, 30mm caliper.
pairs=[]
for c,g in d.groupby('color'):
 old=g[g.source=='old'];new=g[g.source=='new'];xyz=['sx','sy','sz'];dist=np.linalg.norm(new[xyz].to_numpy()[:,None,:]-old[xyz].to_numpy()[None,:,:],axis=2)
 used_n=set();used_o=set()
 for flat in np.argsort(dist,axis=None):
  i,j=np.unravel_index(flat,dist.shape)
  if dist[i,j]>30:break
  if i in used_n or j in used_o:continue
  used_n.add(i);used_o.add(j);a=new.iloc[i];b=old.iloc[j]
  pairs.append(dict(color=c,new_ep=a.ep,old_ep=b.ep,start_gap=dist[i,j],**{k:a[k]-b[k] for k in ['chord','dist_start_slot','net_in','length','bend','peak','sec','late_xy','late_in','endpoint_in','endpoint_in-5','endpoint_in5']}))
pairs=pd.DataFrame(pairs);pairs.to_csv(out/'matched.csv',index=False)
print('medians');print(d.groupby(['color','source'])[['chord','length','bend','peak','sec','late_xy','late_in','endpoint_in','rel_t2','fallback']].median().round(1).to_string())
print('means counts');print(d.groupby(['color','source'])[['late10','late_in','endpoint_in','fallback']].agg(['count','mean']).round(2).to_string())
print('matched medians of paired differences');print(pairs.groupby('color').median(numeric_only=True).round(1).to_string());print(pairs.groupby('color').size())
