from common import *
from lerobot.grad_project.simulation.calibration import block_detections
from scipy.optimize import minimize
from PIL import Image,ImageDraw
cfg=json.load(open(B/'ep353/config.json'));e=Env(B/'ep353/scene.xml',cfg);e.reset()
ci=e.id('camera','top');rot=e.data.cam_xmat[ci].reshape(3,3);pos=e.data.cam_xpos[ci].copy();f=240/np.tan(np.deg2rad(e.model.cam_fovy[ci])/2)
def proj(xyz):
 xyz=(np.array(xyz)-pos)@rot;return np.c_[320+f*xyz[:,0]/-xyz[:,2],240-f*xyz[:,1]/-xyz[:,2]]
def intersect(uv,z):
 d=rot@np.array([(uv[0]-320)/f,-(uv[1]-240)/f,-1]);return pos+d*(z-pos[2])/d[2]
corners=np.array([[x,y,z] for x in [-.02,.02] for y in [-.02,.02] for z in [0,.02]])
def box(p):
 x,y,a=p;c,s=np.cos(a),np.sin(a);xyz=corners.copy();xyz[:,:2]=xyz[:,:2]@np.array([[c,s],[-s,c]])+[x,y];return cv2.boxPoints(cv2.minAreaRect(proj(xyz).astype('float32')))
new=[];tiles=[]
for ep in raw:
 assert 'stack each block' in ' '.join(meta[ep]['tasks'])
 im=actual(ep,0,'top');actual(ep,0,'wrist');det=block_detections(im,roi_y=(45,440));assert len(det)==5,(ep,det)
 # Initial-frame-only manual ROI correction: background/colour ambiguity, before any policy run.
 overrides={411:('blue',(280,345,280,350)),435:('blue',(105,175,170,240)),483:('wood',(80,155,315,390))}
 if ep in overrides:
  color,(x0,x1,y0,y1)=overrides[ep];masked=np.zeros_like(im);masked[y0:y1,x0:x1]=im[y0:y1,x0:x1];det[color]=block_detections(masked,roi_y=(45,440))[color]
 blocks={};quality={};annot=im.copy()
 for color,r in det.items():
  target=np.array(r['rect_pixels']);p=intersect(r['pixel'],.02);q=intersect(target[0],.02);q2=intersect(target[1],.02);angle=np.arctan2(*(q2-q)[[1,0]])
  def loss(v):
   b=box(v);ds=((b[:,None]-target[None])**2).sum(-1);return float(ds.min(0).mean()+ds.min(1).mean())
  fit=minimize(loss,[p[0],p[1],angle],method='Powell',bounds=[(p[0]-.025,p[0]+.025),(p[1]-.025,p[1]+.025),(angle-.8,angle+.8)],options={'maxiter':100,'xtol':1e-6})
  blocks[color]={'position':[float(fit.x[0]),float(fit.x[1]),.0101],'yaw_rad':float(fit.x[2])};quality[color]={'rectangle_error_px':float(np.sqrt(fit.fun/2)),'detected_pixel':r['pixel']}
  cv2.polylines(annot,[box(fit.x).astype('int32')],True,(0,255,255),1);cv2.putText(annot,color,tuple(target.mean(0).astype(int)),0,.45,(255,0,255),1)
 state=raw[ep][0]['observation.state'];e.reset(state,blocks);sim=e.image('top');panel=np.hstack([annot,sim]);cv2.putText(panel,f'ep{ep}: actual detection / frozen calibration reconstruction',(10,25),0,.65,(255,0,0),2);saveim(f'ep{ep}_initial_compare.png',panel)
 tiles.append(Image.fromarray(panel).resize((640,240)));new.append({'episode':ep,'stage':'initial','frame':0,'state':state,'blocks':blocks,'fit':quality})
e.close();write('cases.json',new)
canvas=Image.new('RGB',(1280,960))
for i,im in enumerate(tiles):canvas.paste(im,((i%2)*640,(i//2)*240))
canvas.save(P/'initial_contactsheet.jpg')
write('protocol.json',{'episodes':list(raw),'selection':'Eight predeclared regularly spaced Task2 episodes; no outcome based filtering. All five blocks detected at frame0.','seed':1030,'seconds':35,'model':str(model_path('865')),'calibration':'Frozen ep353 current and cumulative scene for all new episodes. Native initial observation state; block XY/yaw estimated from initial Top bounding rectangles and known40x40x20mm cuboids. Not independently measured 3D ground truth. No per-episode camera, joint, contact or appearance optimization.','comparison':'Actual human/hybrid demonstration vs recorded action replay vs closed-loop865. Task2 only; first35s, not five-stack success. Old353/372 use their previous per-episode calibration.','runtime':{'chunk':50,'remaining_threshold':.2,'assumed_latency_ms':120,'fps':30},'defaults_changed':False})
print('PREPARED',list(raw),flush=True)
