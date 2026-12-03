from extract_frames import ROOT,meta,worker
from pathlib import Path
import pandas as pd,cv2,numpy as np
out=Path(__file__).resolve().parent
d=pd.read_csv(out/'all_cycles.csv')
colors=['Red','Yellow','Wood','Green','Blue']
# Motion extremes plus a missing post-placement detection and a typical case.
samples=[(3,'Blue'),(0,'Red'),(353,'Green')]
for t in [1,2]:
 r=d[(d.task==t)&(d.color=='Blue')].nlargest(1,'down20_net_toward_other_mm').iloc[0]
 samples.append((int(r.episode),'Blue'))
strips=[]
for ep,c in samples:
 r=d[(d.episode==ep)&(d.color==c)].iloc[0]
 row=meta.loc[ep];pre='videos/observation.images.top/'
 path=ROOT/'videos/observation.images.top'/f"chunk-{int(row[pre+'chunk_index']):03}"/f"file-{int(row[pre+'file_index']):03}.mp4"
 steps=[('held',int(r.close+15)),('moving',int((r.close+r.release)/2)),('down 2cm',int(r.down20) if pd.notna(r.down20) else int(r.release-10)),('opening',int(r.release)),('arm away',min(int(r.end),row.length-1)),('episode end',row.length-1)]
 imgs=[]
 for label,f in steps:
  name=f'check-{c}-{f}'
  worker((path,[(round(row[pre+'from_timestamp']*30)+f,ep,name)]))
  im=cv2.imread(f'/tmp/audit575_frames/{ep:03}_{name}.jpg')
  im=cv2.resize(im,(256,192));cv2.putText(im,f'{ep} {c} {label}',(4,185),0,.43,(255,255,255),2);cv2.putText(im,f'{ep} {c} {label}',(4,185),0,.43,(0,0,0),1);imgs.append(im)
 strips.append(np.hstack(imgs))
cv2.imwrite(str(out/'placement_examples.jpg'),np.vstack(strips))
