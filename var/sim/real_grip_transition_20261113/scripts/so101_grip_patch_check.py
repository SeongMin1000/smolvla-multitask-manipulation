import json,shutil
from pathlib import Path
import cv2,numpy as np
P=Path('/home/eslab/lerobot/var/sim/real_grip_transition_20261113');outs=[]
for ep in [353,372]:
 d=np.load(P/f'ep{ep}_frames.npz');frames=d['frames'];start=int(d['start']);event=int(d['event']);ref=event-15-start;gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in frames]
 regions={'finger':[(60,405),(140,295),(235,185),(270,175),(250,320),(190,460),(65,460)],'block':[(303,85),(570,115),(555,365),(300,330)]};disp={};counts={};corrs={};mads={}
 for name,poly in regions.items():
  mask=np.zeros((480,640),np.uint8);cv2.fillPoly(mask,[np.array(poly,np.int32)],255);p0=cv2.goodFeaturesToTrack(gray[ref],maxCorners=80,qualityLevel=.01,minDistance=15,mask=mask,blockSize=5)[:,0].round().astype(int);mov=[];ns=[];ccs=[];md=[]
  for im in gray:
   vals=[];cs=[]
   for x,y in p0:
    radius=10;search=12
    if x<23 or y<23 or x>616 or y>456:continue
    template=gray[ref][y-radius:y+radius+1,x-radius:x+radius+1];area=im[y-radius-search:y+radius+search+1,x-radius-search:x+radius+search+1];score=cv2.matchTemplate(area,template,cv2.TM_CCOEFF_NORMED);_,val,_,loc=cv2.minMaxLoc(score);sx,sy=loc
    if val<.90 or sx in [0,24] or sy in [0,24]:continue
    # Subpixel quadratic peak, bounded to avoid flat/ambiguous peak excursions.
    def sub(v0,v1,v2):
     den=v0-2*v1+v2
     return float(np.clip(.5*(v0-v2)/den,-.5,.5)) if abs(den)>1e-7 else 0.
    dx=sx-search+sub(score[sy,sx-1],score[sy,sx],score[sy,sx+1]);dy=sy-search+sub(score[sy-1,sx],score[sy,sx],score[sy+1,sx]);vals.append([dx,dy]);cs.append(val)
   a=np.array(vals);med=np.median(a,axis=0) if len(a) else np.full(2,np.nan);mov.append(med);ns.append(len(a));ccs.append(float(np.median(cs)) if cs else 0);md.append(float(np.median(np.linalg.norm(a-med,axis=1))) if len(a) else 999)
  disp[name]=np.array(mov);counts[name]=ns;corrs[name]=ccs;mads[name]=md
 rel=disp['block']-disp['finger'];idx=np.arange(len(frames))+start;pre=(idx>=event-15)&(idx<=event-5);post=(idx>=event+15)&(idx<=event+24);base=np.median(rel[pre],axis=0);delta=np.median(rel[post],axis=0)-base
 rows=[{'frame':int(f),'relative_xy_px':(rel[k]-base).tolist(),**{name:{'count':counts[name][k],'median_ncc':corrs[name][k],'median_spread_px':mads[name][k]} for name in regions}} for k,f in enumerate(idx)]
 summary={'episode':ep,'pre_frames':[event-15,event-5],'post_frames':[event+15,event+24],'relative_shift_xy_px':delta.tolist(),'relative_shift_norm_px':float(np.linalg.norm(delta)),'pre_jitter_max_px':float(np.max(np.linalg.norm(rel[pre]-base,axis=1))),'quality':{name:{'min_count_prepost':int(np.min(np.array(counts[name])[pre|post])),'median_ncc_prepost':float(np.median(np.array(corrs[name])[pre|post])),'median_spread_px_prepost':float(np.median(np.array(mads[name])[pre|post]))} for name in regions}}
 (P/f'ep{ep}_patch_tracking.json').write_text(json.dumps(rows,indent=2));outs.append(summary)
(P/'patch_summary.json').write_text(json.dumps(outs,indent=2));shutil.copy2(__file__,P/'scripts'/Path(__file__).name);print(json.dumps(outs,indent=2))
