from pathlib import Path
import json,numpy as np,pandas as pd
root=Path('/mnt/sda1/lerobot_experiments/panda_adaptive_fixedhover_500ep_20261119')
cfg=json.load(open(root/'scene_config.json')); accepted=json.load(open(root/'accepted.json'))
rows=[]
for file in accepted:
 j=json.load(open((root/file).with_suffix('.json')))
 assert j['success'] and j['order']==cfg['order']
 for k,c in enumerate(j['order']):
  target=np.array(cfg['target_center'])+(np.array(cfg['slot_offsets'][k]) if j['task']=='slot' else 0.)
  xy=np.array(j['final']['positions'][c])[:2]
  rows.append(dict(file=file,task=j['task'],color=c,dist_mm=np.linalg.norm(xy-target)*1000))
d=pd.DataFrame(rows)
print(d.groupby('task').dist_mm.agg(['count','median',lambda x:x.quantile(.95),'max',lambda x:(x>=10).sum()]).round(2))
d.to_csv(Path(__file__).with_name('panda_final_offsets.csv'),index=False)
