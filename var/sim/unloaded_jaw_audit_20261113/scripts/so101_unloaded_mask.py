import json
from pathlib import Path
import cv2,numpy as np
P=Path('var/sim/unloaded_jaw_audit_20261113');cases=json.loads((P/'unloaded_cases.json').read_text());tiles=[];out=[]
for r in cases:
 ep=r['episode'];f=r['frame'];im=cv2.cvtColor(cv2.imread(str(P/f'ep{ep}_f{f}_unloaded_real.png')),cv2.COLOR_BGR2RGB);hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV);mask=cv2.inRange(hsv,np.array([120,85,45]),np.array([170,255,255]));n,labels,stats,cent=cv2.connectedComponentsWithStats(mask);masks={}
 for name,side in [('fixed',-1),('moving',1)]:
  candidates=[]
  for i in range(1,n):
   if stats[i,cv2.CC_STAT_AREA]<100:continue
   ys,xs=np.where(labels==i)
   if (side<0 and np.median(xs)<300 and np.max(ys)>450) or (side>0 and np.median(xs)>320 and np.max(ys)>450):candidates.append(i)
  m=np.zeros((480,640),np.uint8)
  if candidates:
   idx=max(candidates,key=lambda i:stats[i,cv2.CC_STAT_AREA]);cnt,_=cv2.findContours((labels==idx).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(m,cnt,-1,1,-1)
  masks[name]=m
 np.savez_compressed(P/f'ep{ep}_f{f}_real_masks.npz',**masks)
 overlay=im.copy()
 for name,col in [('fixed',(0,255,255)),('moving',(0,255,0))]:
  cnt,_=cv2.findContours(masks[name],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(overlay,cnt,-1,col,2)
 tile=cv2.resize(cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR),(320,240));tile=np.vstack([np.full((25,320,3),245,np.uint8),tile]);cv2.putText(tile,f'{ep}:{f} real segmentation',(3,19),0,.5,(0,0,0),1);tiles.append(tile)
 out.append({'episode':ep,'frame':f,'moving_mask_px':int(masks['moving'].sum()),'fixed_mask_px':int(masks['fixed'].sum())})
for ep in [353,372]:
 a=[im for im,r in zip(tiles,cases) if r['episode']==ep];cv2.imwrite(str(P/f'ep{ep}_mask_review.jpg'),np.vstack([np.hstack(a[i:i+3]) for i in range(0,len(a),3)]))
(P/'mask_review.json').write_text(json.dumps(out,indent=2));print(out)
