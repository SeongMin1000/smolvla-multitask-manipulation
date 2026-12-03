from pathlib import Path
import sys,json
import cv2,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
out=Path(__file__).resolve().parent;prev=out.parent/'575_demo_placement_audit_20261122';sys.path.insert(0,str(prev))
import extract_frames as ex
from visual import C,detect
ex.OUT=Path('/tmp/real_task2_original120_paths')
root=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017')
meta=pd.read_parquet(root/'meta/episodes').set_index('episode_index')
s=pd.read_csv(out/'events.csv').query('source=="added"')
if __name__=='__main__':
 groups={}
 for r in s.itertuples():
  m=meta.loc[r.ep];pr='videos/observation.images.top/'
  path=root/'videos/observation.images.top'/f"chunk-{int(m[pr+'chunk_index']):03}"/f"file-{int(m[pr+'file_index']):03}.mp4"
  for k,f in [('start',0),('hover',r.hover),('opening',r.opening),('end',r.clip_end)]:
   groups.setdefault(path,[]).append((round(m[pr+'from_timestamp']*30)+f,r.ep,k))
 with ProcessPoolExecutor(4) as pool:list(pool.map(ex.worker,groups.items()))
 old=pd.read_csv(prev/'top_blocks.csv').query('task==2');med=old.groupby('color')[['u','v','pixels']].median();rows=[]
 for r in s.itertuples():
  for phase,c in [('end',r.color)]+([('start',C[C.index(r.color)-1])] if r.color!='Red' else []):
   im=cv2.imread(str(ex.OUT/f'{r.ep:03}_{phase}.jpg'))
   u,v,area,w,h,n=detect(im,C.index(c))
   rows.append(dict(ep=r.ep,held=r.color,phase=phase,seen=c,u=u,v=v,area=area,width=w,candidates=n,full_size=area>0.78*med.loc[c,'pixels'] and area<1.3*med.loc[c,'pixels']))
 df=pd.DataFrame(rows);df.to_csv(out/'top_check.csv',index=False)
 print('old:',med.to_string());print(df.query('full_size').groupby(['phase','seen'])[['u','v','area']].agg(['count','median','min','max']).round(1).to_string())
 tiles=[]
 for e in [745,760,780,785,798,805,816,825,837,845,858,864]:
  frames=[]
  for k in ['start','hover','end']:
   im=cv2.imread(str(ex.OUT/f'{e:03}_{k}.jpg'));im=cv2.resize(im,(176,132));cv2.putText(im,f'{e} {k}',(4,15),0,.42,(255,255,255),1);frames.append(im)
  tiles.append(np.hstack(frames))
 cv2.imwrite(str(out/'sample_top.jpg'),np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,len(tiles),2)]))
