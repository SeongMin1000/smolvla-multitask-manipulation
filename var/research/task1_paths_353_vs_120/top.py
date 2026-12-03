from pathlib import Path
import sys,json
import pandas as pd,numpy as np,cv2
from concurrent.futures import ProcessPoolExecutor
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'575_demo_placement_audit_20261122'))
import extract_frames as ex
from visual import C,detect
ex.OUT=Path('/tmp/task1_path_imgs')
root=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017')
meta=pd.read_parquet(root/'meta/episodes').set_index('episode_index')
seg=pd.read_csv(out.parent/'placement_exposure_20261122/real_segments.csv').query('episode>=625')
def color(ep): return C[0 if ep<665 else 1 if ep<685 else 2 if ep<705 else 3 if ep<725 else 4]
if __name__=='__main__':
 groups={}
 for r in seg.itertuples():
  ep=r.episode;m=meta.loc[ep];pre='videos/observation.images.top/'
  path=root/'videos/observation.images.top'/f"chunk-{int(m[pre+'chunk_index']):03}"/f"file-{int(m[pre+'file_index']):03}.mp4"
  for k,t in [('start',r.start),('mid',(r.start+r.end_inclusive)//2),('release',r.end_inclusive),('end',int(m.length)-1)]:
   groups.setdefault(path,[]).append((round(m[pre+'from_timestamp']*30)+t,ep,k))
 with ProcessPoolExecutor(4) as pool:list(pool.map(ex.worker,groups.items()))
 rows=[]
 for ep in seg.episode:
  im=cv2.imread(str(ex.OUT/f'{ep:03}_end.jpg'));g=color(ep)
  for i,c in enumerate(C):
   u,v,area,w,h,n=detect(im,i)
   rows.append(dict(ep=ep,assigned=g,detected=c,u=u,v=v,area=area,width=w,n=n))
 pd.DataFrame(rows).to_csv(out/'added_top_raw.csv',index=False)
 for tag,eps in [('check',[625,636,651,664,665,680,685,699,705,718,725,742]),('every',list(seg.episode))]:
  tiles=[]
  for ep in eps:
   im=cv2.imread(str(ex.OUT/f'{ep:03}_end.jpg'))
   if tag=='every': im=im[145:355,150:495]
   im=cv2.resize(im,(180,115));cv2.putText(im,str(ep),(4,14),0,.43,(255,255,255),1); tiles.append(im)
  cv2.imwrite(str(out/f'{tag}.jpg'),np.vstack([np.hstack(tiles[i:i+6]) for i in range(0,len(eps),6)]))
