from pathlib import Path
import numpy as np,pandas as pd,cv2
from top import meta,root,ex,out,C,ProcessPoolExecutor
d=pd.read_csv(out/'cycles.csv');pairs=pd.read_csv(out/'matched.csv')
ends=pd.read_csv(out.parent/'575_demo_placement_audit_20261122/all_cycles.csv').set_index(['episode','color'])
groups={};tiles=[]
for color in C:
 g=pairs[pairs.color==color]; fields=['start_gap','peak','endpoint_in','sec','length']
 vals=g[fields]; delta=(vals-vals.median()).abs()/(vals.quantile(.75)-vals.quantile(.25)).clip(lower=.01)
 match=g.loc[delta.sum(axis=1).idxmin()]
 for tag in ['old','new']:
  ep=int(match[tag+'_ep']);r=d[(d.ep==ep)&(d.color==color)].iloc[0];m=meta.loc[ep];key='videos/observation.images.top/'
  file=root/'videos/observation.images.top'/f"chunk-{int(m[key+'chunk_index']):03}"/f"file-{int(m[key+'file_index']):03}.mp4"
  fs=[int(r.start),(int(r.start)+int(r.event))//2,int(r.event),min(int(ends.loc[(ep,color),'end']),int(m.length)-1) if tag=='old' else int(m.length)-1]
  names=[]
  for i,f in enumerate(fs):
   name=f'compare_{color}_{i}';names.append(name); groups.setdefault(file,[]).append((round(m[key+'from_timestamp']*30)+f,ep,name))
  tiles.append((color,tag,ep,names))
with ProcessPoolExecutor(4) as pool:list(pool.map(ex.worker,groups.items()))
rows=[]
for color,tag,ep,names in tiles:
 imgs=[]
 for label,name in zip(['held','transport','opening','post / clip end'],names):
  im=cv2.imread(str(ex.OUT/f'{ep:03}_{name}.jpg'));im=cv2.resize(im,(248,186))
  hdr=np.zeros((19,248,3),np.uint8);cv2.putText(hdr,f'{color} | {tag} EP{ep} | {label}',(2,14),0,.38,(255,255,255),1);imgs.append(np.vstack([hdr,im]))
 rows.append(np.hstack(imgs))
cv2.imwrite(str(out/'episode_pairs.jpg'),np.vstack(rows))
