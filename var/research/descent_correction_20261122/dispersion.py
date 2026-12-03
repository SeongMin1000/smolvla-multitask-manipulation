"""Camera-estimated within-color dispersion in real demonstrations and physical XY in Panda."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import json

out=Path(__file__).resolve().parent
prior=out.parent/'575_demo_placement_audit_20261122'
corners=json.loads(Path('project/config/target_verifier.json').read_text())['target_polygon']
homography=cv2.getPerspectiveTransform(np.float32(corners),np.float32([[0,0],[200,0],[200,100],[0,100]]))
def table_xy(df):
    return cv2.perspectiveTransform(df[['u','v']].to_numpy(np.float32)[:,None],homography)[:,0]
real=pd.read_csv(prior/'final_top_blocks.csv').query('episode<353').dropna(subset=['u','v']).copy()
real[['x','y']]=table_xy(real)
real['color']=real.color.str.lower()
base=pd.read_csv(prior/'top_blocks.csv').query("task==2 and color=='Red'").dropna(subset=['u','v'])
center=np.median(table_xy(base),axis=0)
panda_root=Path('/mnt/sda1/lerobot_experiments/panda_adaptive_fixedhover_500ep_20261119')
rows=[]
for fname in json.loads((panda_root/'accepted.json').read_text()):
    if not Path(fname).name.startswith('slot_'):
        continue
    j=json.loads((panda_root/fname).with_suffix('.json').read_text())
    for c in j['order']:
        x,y=np.asarray(j['final']['positions'][c])[:2]*1000
        rows.append(dict(episode=fname,color=c,x=x,y=y))
pan=pd.DataFrame(rows)
pan_center=np.array(json.loads((panda_root/'scene_config.json').read_text())['target_center'])*1000
parts=[]
for group,d,ref in [('SO101',real,center),('Panda',pan,pan_center)]:
    for color,g in d.groupby('color'):
        points=g[['x','y']].to_numpy()
        slot=np.median(points,axis=0)
        axis=ref-slot
        separation=np.linalg.norm(axis)
        residual=points-slot
        part=g[['episode','color']].copy()
        part['env']=group
        part['radius_mm']=np.linalg.norm(residual,axis=1)
        part['goal_separation_mm']=separation
        part['inward_mm']=residual@(axis/separation)
        part['inward_fraction']=part.inward_mm/separation
        parts.append(part)
res=pd.concat(parts)
res.to_csv(out/'demo_endpoint_spread.csv',index=False)
print(res.groupby('env').radius_mm.agg(['count','median',lambda x:x.quantile(.90),lambda x:x.quantile(.95)]))
print(res.groupby(['env','color'])[['radius_mm','goal_separation_mm','inward_fraction']].quantile(.9).round(2))
