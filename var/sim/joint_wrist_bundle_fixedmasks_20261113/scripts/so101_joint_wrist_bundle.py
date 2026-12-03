import os,json,time,copy,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,cv2,mujoco
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from lerobot.grad_project.simulation.environment import SO101Environment
os.chdir('/home/eslab/lerobot');P=Path('var/sim/joint_wrist_bundle_fixedmasks_20261113');P.mkdir(exist_ok=True);B=Path('var/sim/wrist_postgeometry_20261113');G=Path('var/sim/geometry_correction_20261113');cases=json.load(open(B/'cases.json'));ann=json.load(open('var/sim/wrist_pose_fov_20261112/annotations.json'));edges=json.load(open('var/sim/wrist_pose_fov_20261112/multiview/summary.json'))['release_visible_edge_metrics']
def write(n,x):(P/n).write_text(json.dumps(x,indent=2))
def segmask(im,k):
 h=cv2.cvtColor(im,cv2.COLOR_RGB2HSV);v=((h[:,:,0]>=112)&(h[:,:,0]<=146)&(h[:,:,1]>75)&(h[:,:,2]>35)) if k=='robot' else (((h[:,:,0]<13)|(h[:,:,0]>162))&(h[:,:,1]>40)&(h[:,:,2]>35));n,l,s,_=cv2.connectedComponentsWithStats(v.astype('uint8'));return l==(1+np.argmax(s[1:,cv2.CC_STAT_AREA])) if n>1 else np.zeros(v.shape,bool)
E={};R={};C={};base={};meshes={};prepared=[]
for ep in [353,372]:
 bp=B/f'ep{ep}';cf=json.load(open(bp/'config.json'));e=SO101Environment(bp/'scene.xml',cf);E[ep]=e;C[ep]=cf;m=e.model;cid=e.id('camera','wrist');base[ep]=(m.cam_pos[cid].copy(),Rotation.from_quat(m.cam_quat[cid][[1,2,3,0]]),float(m.cam_fovy[cid]));r=mujoco.Renderer(m,120,160);r.enable_segmentation_rendering();R[ep]=r;meshes[ep]=[]
 for mn in ['wrist_roll_follower_so101_v1','moving_jaw_so101_v1']:
  g=next(g for g in range(m.ngeom) if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g]==2 and mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_MESH,int(m.geom_dataid[g]))==mn);mid=m.geom_dataid[g];v=m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]].copy();meshes[ep].append((g,v))
for c in cases:
 ep,f=c['episode'],c['frame'];e=E[ep];e.reset(c['state'],c['blocks']);ims={cam:cv2.cvtColor(cv2.imread(str(G/f'ep{ep}_f{f}_real_{cam}.png')),cv2.COLOR_BGR2RGB) for cam in ['top','wrist']};masks={}
 for cam in ims:
  sm=cv2.resize(ims[cam],(160,120))
  for k in ['robot','red']:
   mm=segmask(sm,k)
   if cam=='top':
    h=cv2.cvtColor(sm,cv2.COLOR_RGB2HSV)
    if k=='robot':mm=(h[:,:,0]>=115)&(h[:,:,0]<=151)&(h[:,:,1]>80)&(h[:,:,2]>35)
    else:
     cid=e.id('camera','top');v=(e.data.geom_xpos[e.id('geom','block_red_geom')]-e.data.cam_xpos[cid])@e.data.cam_xmat[cid].reshape(3,3);fac=60/np.tan(np.deg2rad(e.model.cam_fovy[cid])/2);u,vv=80+fac*v[0]/-v[2],60-fac*v[1]/-v[2];yy,xx=np.mgrid[:120,:160];roi=(abs(xx-u)<14)&(abs(yy-vv)<14);mm=((h[:,:,0]<16)|(h[:,:,0]>166))&(h[:,:,1]>45)&(h[:,:,2]>20)&roi
     n,ll,st,_=cv2.connectedComponentsWithStats(mm.astype('uint8'));mm=ll==(1+np.argmax(st[1:,cv2.CC_STAT_AREA])) if n>1 else np.zeros(mm.shape,bool)
   if cam=='wrist' and k=='robot':mm[105:]=False;mm[:,100:]=False
   if cam=='top':
    mm[:25]=False
    if k=='robot':
     rr=R[ep];rr.update_scene(e.data,camera='top');sg=rr.render();ids=np.where(np.all(np.isclose(e.model.geom_rgba[:,:3],C[ep]['materials']['robot'][:3]),axis=1))[0];region=cv2.dilate(np.isin(sg[:,:,0],ids).astype('uint8'),np.ones((11,11),np.uint8)).astype(bool);mm&=region
   masks[cam+'_'+k]=mm
 contours={k:cv2.morphologyEx(v.astype('uint8'),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8)).astype(bool) for k,v in masks.items()};dists={k:cv2.distanceTransform((~v).astype('uint8'),cv2.DIST_L2,3) for k,v in contours.items()};robotids=np.where(np.all(np.isclose(e.model.geom_rgba[:,:3],C[ep]['materials']['robot'][:3]),axis=1))[0]
 prepared.append(dict(case=c,real=ims,masks=masks,contours=contours,dists=dists,robotids=robotids,edge=next((r['points'] for r in edges if r['episode']==ep and r['frame']==f and r['valid']),None)))
def cam(ep,x):
 p,r,f=base[ep];return p+r.apply(np.array(x[5:8])/1000),r*Rotation.from_rotvec(np.deg2rad(x[8:11])),f+x[11]
def setup(it,x):
 c=it['case'];e=E[c['episode']];p,r,f=cam(c['episode'],x);cid=e.id('camera','wrist');e.model.cam_pos[cid]=p;e.model.cam_quat[cid]=r.as_quat()[[3,0,1,2]];e.model.cam_fovy[cid]=f;s=np.array(c['state']);s[:5]+=x[:5];e.reset(s,c['blocks']);return e

def measure(it,x):
 c=it['case'];ep=c['episode'];e=setup(it,x);m,d=e.model,e.data;r=R[ep];rec={k:c[k] for k in ['episode','frame','stage','fit']};loss=0
 for camname in ['top','wrist']:
  r.update_scene(d,camera=camname);s=r.render();ok=s[:,:,1]==mujoco.mjtObj.mjOBJ_GEOM;preds={'robot':ok&(np.isin(s[:,:,0],it['robotids']) if camname=='top' else s[:,:,0]==meshes[ep][0][0]),'red':ok&(s[:,:,0]==e.id('geom','block_red_geom'))}
  if camname=='wrist':preds['robot'][105:]=False;preds['robot'][:,100:]=False
  else:
   for v in preds.values():v[:25]=False
  for k in ['robot']+(['red'] if c['stage']!='initial' else []):
   key=camname+'_'+k;a=it['masks'][key];v=preds[k];iou=(a&v).sum()/max((a|v).sum(),1);b=cv2.morphologyEx(v.astype('uint8'),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8)).astype(bool)
   if b.any() and it['contours'][key].any():
    dist=cv2.distanceTransform((~b).astype('uint8'),cv2.DIST_L2,3);ch=float((dist[it['contours'][key]].mean()+it['dists'][key][b].mean())/2)*4
   else:ch=120
   rec[key+'_iou']=float(iou);rec[key+'_boundary_px']=ch
   # Top robot and visible red occlusion anchor global geometry; wrist controls local mount.
   loss+=(3*(1-iou)+min(ch/(6 if camname=='top' else 12),15))*(1.5 if camname=='top' else 1)
 cid=e.id('camera','wrist');v=(np.array(ann['target_world'])-d.cam_xpos[cid])@d.cam_xmat[cid].reshape(3,3);fac=240/np.tan(np.deg2rad(m.cam_fovy[cid])/2);uv=np.c_[320+fac*v[:,0]/-v[:,2],240-fac*v[:,1]/-v[:,2]]
 if c['stage']=='initial':
  err=float(np.linalg.norm(uv-np.array(ann['target_pixels'][3 if ep==353 else 4]),axis=1).mean());rec['target_corner_px']=err;loss+=min(err/10,15)
 elif it['edge']:
  points=np.array(it['edge']);line=uv[1]-uv[0];err=float(np.abs(line[0]*(points[:,1]-uv[0,1])-line[1]*(points[:,0]-uv[0,0])).mean()/np.linalg.norm(line));rec['target_edge_px']=err;loss+=min(err/10,15)
 depths=[];floor=[];red=e.id('geom','block_red_geom');tables=[e.id('geom',n) for n in ['table_collision','table_collision_left','table_collision_right']]
 for g,vv in meshes[ep]:
  w=vv@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g];local=(w-d.geom_xpos[red])@d.geom_xmat[red].reshape(3,3);depths.append(float(max(np.min(m.geom_size[red]-abs(local),axis=1).max(),0)*1000));valid=np.zeros(len(w),bool)
  for t in tables:valid|=np.all(abs(w[:,:2]-d.geom_xpos[t,:2])<=m.geom_size[t,:2],axis=1)
  floor.append(float(max(-w[valid,2].min(),0)*1000) if valid.any() else 0.)
 rec['CAD_floor_mm']=floor;rec['CAD_block_mm']=depths;loss+=sum((max(v-.5,0)/2)**2 for v in floor)+sum((max(v-1,0)/3)**2 for v in depths);rec['loss']=float(loss);return rec
before=[measure(it,np.zeros(12)) for it in prepared];write('before.json',before);best=[1e9,None];calls=0;last=time.time()
def obj(x):
 global calls,last
 rr=[measure(it,x) for it in prepared if it['case']['fit']];ss={s:np.mean([r['loss'] for r in rr if r['stage']==s]) for s in ['initial','pickup','release']};loss=float((ss['initial']+ss['pickup']+2*ss['release'])/4+.1*np.mean((x[:5]/3)**2)+.02*np.mean((x[5:]/8)**2));calls+=1
 if loss<best[0]:best[:]=[loss,np.array(x)]
 if time.time()-last>20:print('calls',calls,'best',best[0],'x',best[1].round(3),flush=True);last=time.time()
 return loss
start=obj(np.zeros(12));res=minimize(obj,np.zeros(12),method='Powell',bounds=[(-4,4)]*5+[(-10,10)]*3+[(-6,6)]*3+[(-4,4)],options={'maxfev':1800,'maxiter':10,'xtol':.015,'ftol':.0005});x=best[1];after=[measure(it,x) for it in prepared];write('after.json',after);write('fit.json',{'joint_delta_deg':x[:5].tolist(),'camera_delta_mm_rotvec_deg_fovy':x[5:].tolist(),'objective_before':start,'objective_after':best[0],'calls':calls,'message':str(res.message)})
for ep in [353,372]:
 out=P/f'ep{ep}';out.mkdir();cf=copy.deepcopy(C[ep]);cf['joint_offsets_deg']=(np.array(cf['joint_offsets_deg'])+x[:5]).tolist();p,r,f=cam(ep,x);cf['cameras']['wrist'].update(position=p.tolist(),xyaxes=r.as_matrix()[:,:2].T.ravel().tolist(),fovy=f);cf['status']='Joint/wrist bundle IMAGE FIT CANDIDATE; not physical calibration or validated rollout';tree=ET.parse(B/f'ep{ep}'/'scene.xml');n=tree.find(".//camera[@name='wrist']");n.attrib.pop('xyaxes',None);n.set('pos',' '.join(map(str,p)));n.set('quat',' '.join(map(str,r.as_quat()[[3,0,1,2]])));n.set('fovy',str(f))
 for i,name in enumerate(['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll']):
  for n,k in [(tree.find(f".//joint[@name='{name}']"),'range'),(tree.find(f".//actuator/*[@name='{name}']"),'ctrlrange')]:n.set(k,' '.join(map(str,np.fromstring(n.get(k),sep=' ')+np.deg2rad(x[i]))))
 tree.write(out/'scene.xml',encoding='unicode');write(f'ep{ep}/config.json',cf)
for it in prepared:
 c=it['case'];ep,f=c['episode'],c['frame']
 for camname in ['top','wrist']:
  imgs=[it['real'][camname]]
  for tag,delta in [('before',np.zeros(12)),('after',x)]:
   e=setup(it,delta);im=e.image(camname);imgs.append(im);cv2.imwrite(str(P/f'ep{ep}_f{f}_{tag}_{camname}.png'),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
  cv2.imwrite(str(P/f'ep{ep}_f{f}_real_{camname}.png'),cv2.cvtColor(imgs[0],cv2.COLOR_RGB2BGR));cv2.imwrite(str(P/f'ep{ep}_f{f}_comparison_{camname}.jpg'),cv2.cvtColor(np.hstack(imgs),cv2.COLOR_RGB2BGR))
write('cases.json',cases);write('protocol.json',{'variables':'Shared first5joint offset delta and shared wrist local camera delta, retaining per-session mount baseline. No block pose/size,Top camera,friction,color,gain changes.','fit':'8 historical poses,4 mid-release check only; constrained by CAD floor and block penetration. No policy feedback.','limitation':'Masks approximate. Joint and camera fits coupled, not unique physical calibration. No visual meshes warped or real frame pasted.'})
for r in R.values():r.close()
for e in E.values():e.close()
print('DONE',flush=True)
