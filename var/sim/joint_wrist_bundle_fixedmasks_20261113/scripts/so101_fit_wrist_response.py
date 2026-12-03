import json
from pathlib import Path
import numpy as np,cv2
from scipy.interpolate import PchipInterpolator
P=Path('var/sim/joint_wrist_bundle_fixedmasks_20261113');cases=json.load(open(P/'cases.json'));train=[c for c in cases if c['fit']]
def rgb(p):return cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
def masks(im):
 h=cv2.cvtColor(im,cv2.COLOR_RGB2HSV);return {'paper':(h[:,:,1]<65)&(h[:,:,2]>120),'robot':(h[:,:,0]>112)&(h[:,:,0]<148)&(h[:,:,1]>80)&(h[:,:,2]>35),'red':((h[:,:,0]<13)|(h[:,:,0]>162))&(h[:,:,1]>65)&(h[:,:,2]>35),'dark':(h[:,:,2]<65)&(h[:,:,1]<160)}
y,x=np.mgrid[:480,:640];x=(x-320)/320;y=(y-240)/240;features=np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],-1);X=[];Y=[]
for c in train:
 pre=f"ep{c['episode']}_f{c['frame']}";real=rgb(P/f'{pre}_real_wrist.png');sim=rgb(P/f'{pre}_after_wrist.png');mr,ms=masks(real),masks(sim);ok=cv2.erode((mr['paper']&ms['paper']).astype('uint8'),np.ones((11,11),np.uint8)).astype(bool);yy,xx=np.where(ok);yy,xx=yy[::40],xx[::40];X.append(features[yy,xx]);Y.append(np.log(np.maximum(real[yy,xx],1)/np.maximum(sim[yy,xx],1)))
X=np.concatenate(X);Y=np.concatenate(Y);co=np.linalg.lstsq(X,Y,rcond=None)[0]
for _ in range(6):
 residual=Y-X@co;w=np.minimum(1,.10/np.maximum(np.linalg.norm(residual,axis=1),1e-6));co=np.linalg.solve(X.T@(w[:,None]*X)+np.eye(6)*.1,X.T@(w[:,None]*Y))
gain=np.clip(np.exp(features@co),.65,1.55);points={k:[[],[]] for k in ['paper','robot','red','dark']}
for c in train:
 pre=f"ep{c['episode']}_f{c['frame']}";real=rgb(P/f'{pre}_real_wrist.png');sim=rgb(P/f'{pre}_after_wrist.png');mr,ms=masks(real),masks(sim);adjust=np.clip(sim*gain,0,255)
 for k in points:
  ok=cv2.erode((mr[k]&ms[k]).astype('uint8'),np.ones((5,5),np.uint8)).astype(bool)
  if ok.sum()>100:points[k][0].append(np.median(adjust[ok],axis=0));points[k][1].append(np.median(real[ok],axis=0))
luts=[];knots=[]
for ch in range(3):
 pairs=[(0.,0.),(255.,255.)]
 for k,(a,b) in points.items():
  if a:pairs.append((float(np.median(np.array(a)[:,ch])),float(np.median(np.array(b)[:,ch]))))
 pairs.sort();xx=np.array([p[0] for p in pairs]);yy=np.maximum.accumulate([p[1] for p in pairs]);keep=np.r_[True,np.diff(xx)>1];xx,yy=xx[keep],yy[keep];luts.append(np.clip(PchipInterpolator(xx,yy)(np.arange(256)),0,255));knots.append(list(zip(xx.tolist(),yy.tolist())))
lut=np.array(luts).T
rows=[]
for c in cases:
 pre=f"ep{c['episode']}_f{c['frame']}";real=rgb(P/f'{pre}_real_wrist.png');sim=rgb(P/f'{pre}_after_wrist.png');adjust=np.clip(sim*gain,0,255).astype('uint8');out=np.stack([lut[adjust[:,:,ch],ch] for ch in range(3)],-1);out=cv2.GaussianBlur(out.astype('float32'),(0,0),.65);out=np.clip(out,0,255).astype('uint8');cv2.imwrite(str(P/f'{pre}_appearance_wrist.png'),cv2.cvtColor(out,cv2.COLOR_RGB2BGR));cv2.imwrite(str(P/f'{pre}_appearance_comparison.jpg'),cv2.cvtColor(np.hstack([real,sim,out]),cv2.COLOR_RGB2BGR));mr,ms=masks(real),masks(sim);row={'episode':c['episode'],'frame':c['frame'],'stage':c['stage'],'fit':c['fit']}
 for k in mr:
  ok=cv2.erode((mr[k]&ms[k]).astype('uint8'),np.ones((5,5),np.uint8)).astype(bool)
  if ok.sum()>100:row[k+'_RGB_MAE_before']=float(abs(real.astype(float)-sim)[ok].mean());row[k+'_RGB_MAE_after']=float(abs(real.astype(float)-out)[ok].mean())
 rows.append(row)
(P/'appearance_metrics.json').write_text(json.dumps(rows,indent=2));(P/'wrist_response.json').write_text(json.dumps({'gain_log_polynomial_RGB':co.tolist(),'gain_basis':['1','x','y','x2','xy','y2'],'normalized_xy':'x=(u-320)/320,y=(v-240)/240','gain_clip':[.65,1.55],'RGB_LUT':lut.tolist(),'blur_sigma_px':.65,'knots':knots,'method':'Same low-order camera-response function for all scenes; fitted on 8 historical frames. No real pixels, texture copying, spatial warping, masks or scene labels used during application. Approximate appearance correction not measured camera ISP.'},indent=2));print(json.dumps({'knots':knots,'rows':rows},indent=2))
