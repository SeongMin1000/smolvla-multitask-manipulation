from pathlib import Path
import json,sys,subprocess,hashlib
import numpy as np,pandas as pd,pyarrow.dataset as ds
def median_filter(x,size):
 return np.median(np.lib.stride_tricks.sliding_window_view(np.pad(x,size//2,mode="edge"),size),axis=-1)
ROOT=Path.cwd();OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'project/scripts/tools'))
from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_transport_direction import JOINTS,release_frame,COLORS
data=next((ROOT/'eslab1234').glob('*755*'))
cols=['frame_index','task_index','episode_index','action','observation.state']
def read(path):
 return ds.dataset(path/'data',format='parquet').to_table(columns=cols,filter=ds.field('episode_index')<575).to_pandas().sort_values(['episode_index','frame_index']).reset_index(drop=True)
df=read(data)
orig=read(Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017'))
for k in cols:
 if k in ('action','observation.state'):
  assert np.array_equal(np.stack(df[k]),np.stack(orig[k])),k
 else: assert df[k].equals(orig[k]),k
del orig
geo=json.load(open('outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation/validation.json'))
fk=URDFFK(geo['urdf']);assert hashlib.sha256(Path(geo['urdf']).read_bytes()).hexdigest()==geo['urdf_sha256'];fk.validate()
normal=np.array(geo['table_plane_normal'])
b1=np.array([1.,0.,0.]);b1-=normal*b1.dot(normal);b1/=np.linalg.norm(b1)
axes=np.stack([b1,np.cross(normal,b1),normal],1)
ann=json.load(open(data/'meta/rwfm_learn_segments.json'))['episodes']
poses=json.loads(subprocess.check_output(['git','show','71c125aa3:project/config/runtime.json']))['poses']
observe,hover=[np.array([poses[n][k] for k in JOINTS]) for n in ['observe','stack_hover']]
series={};rows=[]; paths=[]
for ep,p in df.groupby('episode_index'):
 task=1 if ep<353 else 2
 assert (p.task_index==task-1).all() and np.array_equal(p.frame_index,np.arange(len(p)))
 a,s=[np.stack(p[k]) for k in ('action','observation.state')]
 xyz=fk.points(s)@axes*1000;series[ep]=xyz
 for c,cy in zip(COLORS,ann[str(ep)]['cycles'],strict=True):
  start,stop,close=[cy[k] for k in ('mask_start_frame','mask_end_frame','close_frame')]
  r35=release_frame(a,start,stop,observe)
  held=float(np.median(s[close+12:close+21,5]))
  threshold=max(float(np.min(a[close:start+1,5]))+5,held-0.5)
  gate=start
  if task==2:
   gate=start+int(np.argmin(np.linalg.norm(a[start:stop,:5]-hover,axis=1)))
  open_mask=(a[gate:stop,5]>=threshold)&(np.sqrt(np.mean((a[gate:stop,:5]-observe)**2,axis=1))>10)
  run=np.flatnonzero(open_mask[2:]&open_mask[1:-1]&open_mask[:-2])
  r=int(gate+run[0]) if len(run) else r35
  if task==2: r=r35
  row=dict(episode=ep,task=task,color=c,close=close,end=stop,release=r,release35=r35,threshold=threshold)
  if r is not None and r>close:
   z=median_filter(xyz[:,2],size=5)
   if task==2:
    dist=np.linalg.norm(a[close:r,:5]-hover,axis=1);h=close+int(np.argmin(dist))
    row.update(hover=h,hover_joint_distance=float(dist.min()))
   else:h=close
   for ht in [10,20,30]:
    ids=np.flatnonzero(z[h:r]>=z[r]+ht)
    if len(ids):row['down'+str(ht)]=int(h+ids[-1])
   row.update(x=xyz[r,0],y=xyz[r,1],z=xyz[r,2])
   pts=xyz[close:r+1]
   for frame,point in enumerate(pts,close):
    paths.append((ep,c,frame,*point))
  rows.append(row)
d=pd.DataFrame(rows)
refs=d.groupby(['task','color'])[['x','y']].median()
for i,row in d.dropna(subset=['release']).iterrows():
 t=int(row.task);c=row.color;r=int(row.release);ep=int(row.episode);xy=series[ep][:,:2];p=xy[r]
 own=refs.loc[t,c].to_numpy();other=refs.loc[3-t,c].to_numpy();axis=(other-own)/np.linalg.norm(other-own)
 d.loc[i,'release_toward_other_mm']=(p-own)@axis
 d.loc[i,'release_nearer_other']=float(np.linalg.norm(p-other)<np.linalg.norm(p-own))
 for label,frame in [('hover',row.get('hover')),('down20',row.get('down20')),('down10',row.get('down10')),('down30',row.get('down30')),('last15',max(row.close,r-15))]:
  if pd.isna(frame):continue
  chunk=xy[int(frame):r+1]; disp=chunk-chunk[0]
  d.loc[i,label+'_net_toward_other_mm']=disp[-1]@axis
  d.loc[i,label+'_peak_toward_other_mm']=np.max(disp@axis)
  d.loc[i,label+'_net_planar_mm']=np.linalg.norm(disp[-1])
d.to_csv(OUT/'all_cycles.csv',index=False)
pd.DataFrame(paths,columns=['episode','color','frame','x_mm','y_mm','z_mm']).to_csv(OUT/'trajectories.csv.gz',index=False,float_format='%.2f')
print('original rows matched',len(df))
print(d.groupby(['task','color'])[['release','down20','hover_joint_distance','down20_net_toward_other_mm','down20_net_planar_mm','release_nearer_other']].agg(['count','median','mean']).round(1).to_string())
