from pathlib import Path
import json,cv2,numpy as np
P=Path('/home/eslab/lerobot/var/sim/gripper_pose_isolation_20261113');cases=json.load(open(P/'cases.json'));metrics=[];tiles=[]
for c in cases:
 ep,f=c['episode'],c['frame'];im=cv2.imread(str(P/f'ep{ep}_f{f}_real_wrist.png'));h=cv2.cvtColor(im,cv2.COLOR_BGR2HSV);mask=((h[:,:,0]>=120)&(h[:,:,0]<=165)&(h[:,:,1]>85)&(h[:,:,2]>65)).astype('uint8');mask[:,325:]=0;mask[:80]=0
 n,l,st,_=cv2.connectedComponentsWithStats(mask);mask=(l==1+np.argmax(st[1:,cv2.CC_STAT_AREA])).astype('uint8');cnt,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);mask[:]=0;cv2.drawContours(mask,cnt,-1,1,cv2.FILLED)
 sim=np.load(P/f'ep{ep}_f{f}_masks.npz')['fixed'];pts=[]
 for x in range(80,261):
  a=np.flatnonzero(mask[:,x]);b=np.flatnonzero(sim[:,x]);
  if len(a) and len(b) and 100<a[0]<400 and 100<b[0]<400:pts.append([x,int(a[0]),int(b[0])])
 a=np.array(pts);diff=a[:,1]-a[:,2];metric={'episode':ep,'frame':f,'stage':c['stage'],'valid_columns':len(a),'outer_edge_median_signed_y_px_real_minus_sim':float(np.median(diff)),'outer_edge_median_absolute_y_px':float(np.median(abs(diff))),'outer_edge_p90_absolute_y_px':float(np.percentile(abs(diff),90)),'definition':'Visible upper-left fixed-finger outer contour, columns80..260;vertical pixel discrepancy, NOT perpendicular boundary distance ormm.'};metrics.append(metric)
 for x,yr,ys in pts:cv2.circle(im,(x,yr),1,(0,255,0),-1);cv2.circle(im,(x,ys),1,(255,255,0),-1)
 cv2.imwrite(str(P/f'ep{ep}_f{f}_edge_check.png'),im);cv2.imwrite(str(P/f'ep{ep}_f{f}_real_fixed_mask.png'),mask*255)
 t=cv2.resize(im,(320,240));cv2.putText(t,f'{ep}:{f} dy={np.median(diff):.1f}px',(5,25),0,.5,(0,0,0),3);cv2.putText(t,f'{ep}:{f} dy={np.median(diff):.1f}px',(5,25),0,.5,(255,255,255),1);tiles.append(t)
(P/'fixed_edge_metrics.json').write_text(json.dumps(metrics,indent=2));cv2.imwrite(str(P/'fixed_edge_review.jpg'),np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]))
for ep in [353,372]:
 v=[r['outer_edge_median_signed_y_px_real_minus_sim'] for r in metrics if r['episode']==ep];print(ep,v,'median',np.median(v))
