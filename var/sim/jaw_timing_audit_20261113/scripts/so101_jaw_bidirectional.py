import json,shutil
from pathlib import Path
import cv2,numpy as np
from scipy.optimize import minimize_scalar
P=Path('var/sim/jaw_timing_audit_20261113');clips=json.loads((P/'clips.json').read_text());rows=[];epout=[]
def masks(im):
 hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV);raw=cv2.inRange(hsv,np.array([120,85,40]),np.array([170,255,255]));n,lab,st,ct=cv2.connectedComponentsWithStats(raw);out={}
 for name in ['fixed','moving']:
  ids=[i for i in range(1,n) if st[i,4]>500 and ((ct[i,0]<300 and st[i,1]+st[i,3]>450) if name=='fixed' else ct[i,0]>500)]
  m=np.zeros(raw.shape,np.uint8)
  if ids:
   i=max(ids,key=lambda i:st[i,4]);cs,_=cv2.findContours((lab==i).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(m,cs,-1,1,-1)
  out[name]=m
 return out
for ep in sorted(set(r['episode'] for r in clips)):
 segment={};review=[]
 for stage in ['opening','closing']:
  d=np.load(P/f'ep{ep}_{stage}.npz');ims=d['frames'];start=int(d['start']);q=d['state'];fs=np.arange(len(q))+start
  # Exclude prior block release: terminal decline starts after the LAST q>=35 sample.
  k0=0 if stage=='opening' else int(np.where(q>=35)[0][-1]+1);seg=[]
  for k in range(k0,len(q)):
   if not 24<=q[k]<=33:continue
   mm=masks(ims[k]);ys,xs=np.where(mm['fixed']);gaps=[];samples=[]
   if len(xs):
    tip=int(ys.min())
    for y in range(tip+20,tip+51):
     a=np.where(mm['fixed'][y])[0];b=np.where(mm['moving'][y])[0]
     if len(a)>3 and len(b)>3:gaps.append(float(b.min()-a.max()));samples.append([int(a.max()),int(b.min()),y])
   if len(gaps)<20:continue
   r={'episode':ep,'stage':stage,'frame':int(fs[k]),'state_q':float(q[k]),'gap':float(np.median(gaps)),'valid_rows':len(gaps)};rows.append(r);seg.append(r)
   if len(seg)%3==1:
    im=ims[k].copy()
    for name,col in [('fixed',(0,255,255)),('moving',(0,255,0))]:
     cs,_=cv2.findContours(mm[name],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(im,cs,-1,col,1)
    for x0,x1,y in samples[::5]:cv2.line(im,(x0,y),(x1,y),(255,255,0),1)
    tile=cv2.resize(cv2.cvtColor(im,cv2.COLOR_RGB2BGR),(320,240));tile=np.vstack([np.full((25,320,3),245,np.uint8),tile]);cv2.putText(tile,f'{stage} f{fs[k]} q{q[k]:.2f} gap{r["gap"]:.0f}',(3,19),0,.42,(0,0,0),1);review.append(tile)
  segment[stage]={'records':seg,'frames':fs,'q':q}
 a=segment['opening']['records'];b=segment['closing']['records'];result={'episode':ep,'opening_valid':len(a),'closing_valid':len(b)}
 if a and b:
  # Compare same visible opening in the SAME real camera, no MuJoCo mapping fit.
  lo=max(min(v['gap'] for v in a),min(v['gap'] for v in b));hi=min(max(v['gap'] for v in a),max(v['gap'] for v in b));result['common_gap_range_px']=[lo,hi]
  if hi-lo>=15 and len(b)>=3:
   targets=np.arange(np.ceil(lo/5)*5,hi+.01,5);times={}
   for stage,rr in [('opening',a),('closing',b)]:
    gaps=np.array([v['gap'] for v in rr]);f=np.array([v['frame'] for v in rr]);order=np.argsort(gaps);unique=np.unique(gaps);uf=np.array([np.median(f[gaps==g]) for g in unique]);times[stage]=np.interp(targets,unique,uf)
   def pairs(lag):
    qs={stage:np.interp(times[stage]-lag,segment[stage]['frames'],segment[stage]['q']) for stage in ['opening','closing']};return qs['opening']-qs['closing']
   lags=np.arange(-3,4.001,.025);loss=np.array([np.mean(np.abs(pairs(l))) for l in lags]);best=float(lags[loss.argmin()]);result.update({'target_gaps_px':targets.tolist(),'opening_crossing_frames':times['opening'].tolist(),'closing_crossing_frames':times['closing'].tolist(),'q_difference_without_lag':pairs(0).tolist(),'best_lag_frames':best,'best_lag_ms':best/30*1000,'mae_native_without_lag':float(np.mean(abs(pairs(0)))),'mae_native_best':float(loss.min()),'q_difference_with_lag':pairs(best).tolist(),'lag_curve':[{'lag':float(l),'mae':float(v)} for l,v in zip(lags,loss)]})
 epout.append(result)
 while len(review)%3:review.append(np.zeros_like(review[0]))
 if review:cv2.imwrite(str(P/f'ep{ep}_measurement_review.jpg'),np.vstack([np.hstack(review[i:i+3]) for i in range(0,len(review),3)]))
 print({k:v for k,v in result.items() if k not in ['lag_curve','target_gaps_px','opening_crossing_frames','closing_crossing_frames','q_difference_without_lag','q_difference_with_lag']},flush=True)
(P/'measurements.json').write_text(json.dumps(rows,indent=2));(P/'bidirectional.json').write_text(json.dumps(epout,indent=2));shutil.copy2(__file__,P/'scripts'/Path(__file__).name)
