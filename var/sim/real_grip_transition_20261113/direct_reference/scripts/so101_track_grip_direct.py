import json, shutil, subprocess
from pathlib import Path
import cv2, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P0=Path('/home/eslab/lerobot/var/sim/real_grip_transition_20261113')
P=P0/'direct_reference';P.mkdir(exist_ok=True);(P/'scripts').mkdir(exist_ok=True)
shutil.copy2(P0/'recorded_joints.json',P/'recorded_joints.json')
for ep in [353,372]:
 if not (P/f'ep{ep}_frames.npz').exists():(P/f'ep{ep}_frames.npz').symlink_to(P0/f'ep{ep}_frames.npz')
raw={(r['episode'],r['frame']):r for r in json.loads((P/'recorded_joints.json').read_text())}
allout=[]
for ep in [353,372]:
 d=np.load(P/f'ep{ep}_frames.npz');frames=d['frames'][:50];start=int(d['start']);event=int(d['event']);ref=event-15-start
 gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in frames]
 # Interior image coordinates, excluding object boundaries and background.
 regions={'finger':[(60,405),(140,295),(235,185),(270,175),(250,320),(190,460),(65,460)],'block':[(303,85),(570,115),(555,365),(300,330)]}
 tracks={};review=frames[ref].copy()
 for name,poly in regions.items():
  mask=np.zeros((480,640),np.uint8);cv2.fillPoly(mask,[np.array(poly,np.int32)],255)
  p0=cv2.goodFeaturesToTrack(gray[ref],maxCorners=100,qualityLevel=.005,minDistance=8,mask=mask,blockSize=5)
  print(ep,name,'initial',0 if p0 is None else len(p0),flush=True)
  if p0 is None or len(p0)<5:raise RuntimeError((ep,name,'too few features'))
  pts=np.full((len(frames),len(p0),2),np.nan);pts[ref]=p0[:,0]
  for direction in [-1,1]:
   prev=p0.copy();ids=np.arange(len(p0));old=ref
   for k in range(ref+direction,len(frames) if direction==1 else -1,direction):
    prev=p0.copy();ids=np.arange(len(p0));old=ref
    nxt,ok,err=cv2.calcOpticalFlowPyrLK(gray[old],gray[k],prev,None,winSize=(25,25),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    back,ok2,_=cv2.calcOpticalFlowPyrLK(gray[k],gray[old],nxt,None,winSize=(25,25),maxLevel=3)
    good=(ok[:,0]>0)&(ok2[:,0]>0)&(np.linalg.norm(back[:,0]-prev[:,0],axis=1)<1.5)&(err[:,0]<50)
    ids=ids[good];prev=nxt[good];pts[k,ids]=prev[:,0];old=k
    if len(ids)<5:raise RuntimeError((ep,name,k,'lost features'))
  models=[];residuals=[];counts=[]
  for k in range(len(frames)):
   valid=np.isfinite(pts[k,:,0]);a=p0[:,0][valid];b=pts[k,valid]
   M,inlier=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=1.5,maxIters=4000,confidence=.999)
   if M is None:raise RuntimeError('fit failed')
   pred=a@M[:,:2].T+M[:,2];inl=inlier[:,0].astype(bool);residuals.append(float(np.median(np.linalg.norm(pred-b,axis=1)[inl])));counts.append(int(inl.sum()));models.append(np.vstack([M,[0,0,1]]))
  tracks[name]={'pts':pts,'models':np.array(models),'residuals':residuals,'counts':counts,'n_initial':len(p0)}
  col=(0,255,255) if name=='finger' else (0,255,0)
  cv2.polylines(review,[np.array(poly,np.int32)],True,col,1)
  for x,y in p0[:,0]:cv2.circle(review,(round(float(x)),round(float(y))),3,col,-1)
 cv2.imwrite(str(P/f'ep{ep}_tracking_features.png'),cv2.cvtColor(review,cv2.COLOR_RGB2BGR))
 rel=np.linalg.inv(tracks['finger']['models'])@tracks['block']['models'];anchor=np.array([435.,220.,1.]);center=(rel@anchor)[:,:2];angle=np.rad2deg(np.arctan2(rel[:,1,0],rel[:,0,0]));scale=np.hypot(rel[:,0,0],rel[:,1,0]);fidx=np.arange(len(frames))+start;times=(fidx-event)/30
 pre=(fidx>=event-15)&(fidx<=event-5);post=(fidx>=event+15)&(fidx<=event+24)
 base=np.median(center[pre],axis=0);delta=np.median(center[post],axis=0)-base
 feedback=np.array([raw[ep,int(f)]['state'][5] for f in fidx]);cmd=np.array([raw[ep,int(f)]['action'][5] for f in fidx]);dist=np.linalg.norm(center-base,axis=1)
 summary={'episode':ep,'event_frame':event,'reference_frame':start+ref,'pre_frames':[event-15,event-5],'post_frames':[event+15,event+24],'block_anchor_in_reference_px':anchor[:2].tolist(),'relative_block_shift_xy_px':delta.tolist(),'relative_block_shift_norm_px':float(np.linalg.norm(delta)),'rotation_change_deg':float(np.median(angle[post])-np.median(angle[pre])),'scale_change_percent':float((np.median(scale[post])/np.median(scale[pre])-1)*100),'pre_jitter_median_px':float(np.median(dist[pre])),'pre_jitter_max_px':float(np.max(dist[pre])),'feedback_pre':float(np.median(feedback[pre])),'feedback_post':float(np.median(feedback[post])),'tracking':{name:{'initial_points':v['n_initial'],'min_inliers':min(v['counts']),'median_residual_px':float(np.median(v['residuals'])),'max_median_residual_px':max(v['residuals'])} for name,v in tracks.items()}}
 allout.append(summary)
 rows=[{'frame':int(f),'time':float(times[k]),'command':float(cmd[k]),'feedback':float(feedback[k]),'relative_dx':float(center[k,0]-base[0]),'relative_dy':float(center[k,1]-base[1]),'angle_deg':float(angle[k]),'scale':float(scale[k]),'finger_inliers':tracks['finger']['counts'][k],'block_inliers':tracks['block']['counts'][k]} for k,f in enumerate(fidx)];(P/f'ep{ep}_tracking.json').write_text(json.dumps(rows,indent=2))
 fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
 axes[0].plot(times,cmd,label='Recorded command');axes[0].plot(times,feedback,label='Recorded feedback');axes[0].set_ylabel('Native jaw units');axes[0].legend()
 axes[1].plot(times,center[:,0]-base[0],label='Block x relative to fixed finger');axes[1].plot(times,center[:,1]-base[1],label='Block y relative to fixed finger');axes[1].set_ylabel('Pixels');axes[1].legend()
 axes[2].plot(times,angle-np.median(angle[pre]),label='Relative in-plane rotation');axes[2].set_ylabel('Degrees');axes[2].set_xlabel('Seconds from command transition');axes[2].legend()
 for ax in axes:ax.axvline(0,color='k',ls='--',alpha=.4);ax.grid(alpha=.2)
 fig.suptitle(f'Episode {ep}: real wrist video, fixed-finger-relative tracking');fig.tight_layout();fig.savefig(P/f'ep{ep}_tracking_plot.png',dpi=140);plt.close(fig)
 # Fixed-finger registration only for inspection, raw videos remain separate.
 baseline=frames[ref];writer=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x520','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(P/f'ep{ep}_tracked_comparison.mp4')],stdin=subprocess.PIPE)
 for k,im in enumerate(frames):
  registered=cv2.warpAffine(im,np.linalg.inv(tracks['finger']['models'][k])[:2],(640,480));overlay=cv2.addWeighted(baseline,.5,registered,.5,0);annot=im.copy()
  for name,v in tracks.items():
   for x,y in v['pts'][k]:
    if np.isfinite(x):cv2.circle(annot,(round(float(x)),round(float(y))),2,(0,255,255) if name=='finger' else (0,255,0),-1)
  out=np.vstack([np.hstack([annot,overlay]),np.full((40,1280,3),245,np.uint8)]);cv2.putText(out,f'ep{ep} f{int(fidx[k])} t={times[k]:+.2f}s cmd={cmd[k]:.2f} state={feedback[k]:.2f} | right: 50% reference + finger-registered current',(5,506),0,.50,(0,0,0),1);writer.stdin.write(out.tobytes())
 writer.stdin.close();assert writer.wait()==0
(P/'tracking_summary.json').write_text(json.dumps(allout,indent=2));shutil.copy2(__file__,P/'scripts'/Path(__file__).name);print(json.dumps(allout,indent=2))
