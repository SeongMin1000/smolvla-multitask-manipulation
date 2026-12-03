from pathlib import Path
import json,h5py,numpy as np,pandas as pd
out=Path(__file__).resolve().parent
raw=Path('/mnt/sda1/lerobot_experiments/panda_adaptive_fixedhover_500ep_20261119')
config=json.load(open(raw/'scene_config.json'))
rows=[]
for fname in json.load(open(raw/'accepted.json')):
 with h5py.File(raw/fname) as f:
  rec=json.loads(f.attrs['record']); k=f['phase'][:]; c=f['color'][:]; g=json.loads(f['geometry_json'][()])
  for i,name in enumerate(rec['order']):
   start=next(x['frame'] for x in rec['events'] if x['event']=='lift' and x['color']==name)
   end=int(np.flatnonzero((k==b'release')&(c==name.encode()))[0])-1
   seq=g[start:end+1]
   for kind,pts in [('hand',np.array([x['eef_xyz'] for x in seq])),('block',np.array([x['positions'][name] for x in seq]))]:
    at=np.flatnonzero(pts[:,2]>=pts[-1,2]+.02);assert len(at)
    delta=(pts[-1,:2]-pts[at[-1],:2])*1000;axis=np.array(config['slot_offsets'][i]);axis/=np.linalg.norm(axis)
    rows.append((fname,rec['task'],name,kind,np.linalg.norm(delta),delta@axis*(1 if rec['task']=='stack' else -1)))
d=pd.DataFrame(rows,columns=['file','task','color','point','last20_planar_mm','toward_other_mm'])
d.to_csv(out/'panda_demo_last20.csv',index=False)
print(d.groupby(['point','task']).last20_planar_mm.agg(['count','median',lambda x:x.quantile(.95),'max']))
