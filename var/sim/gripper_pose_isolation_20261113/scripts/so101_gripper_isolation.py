import json,hashlib,subprocess,shutil
from pathlib import Path
import numpy as np, cv2, mujoco,pyarrow.parquet as pq
from lerobot.grad_project.simulation.environment import SO101Environment
P=Path('/home/eslab/lerobot/var/sim/gripper_pose_isolation_20261113');P.mkdir(exist_ok=False)
B=P.parent/'joint_wrist_bundle_fixedmasks_20261113';D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017')
profile=json.load(open(B/'wrist_response.json'));yy,xx=np.mgrid[:480,:640];xx=(xx-320)/320;yy=(yy-240)/240;feat=np.stack([np.ones_like(xx),xx,yy,xx*xx,xx*yy,yy*yy],-1);gain=np.clip(np.exp(feat@np.array(profile['gain_log_polynomial_RGB'])),*profile['gain_clip']);lut=np.array(profile['RGB_LUT'])
def response(im):
 a=np.clip(im*gain,0,255).astype('uint8');out=np.stack([lut[a[:,:,ch],ch] for ch in range(3)],-1);return np.clip(cv2.GaussianBlur(out.astype('float32'),(0,0),profile['blur_sigma_px']),0,255).astype('uint8')
def write(n,x):(P/n).write_text(json.dumps(x,indent=2))
def save(n,im):cv2.imwrite(str(P/n),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
rows=pq.read_table(D/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','observation.state','action'],filters=[('episode_index','in',[353,372])]).to_pylist();raw={(r['episode_index'],r['frame_index']):r for r in rows};meta={r['episode_index']:r for r in pq.read_table(D/'meta/episodes/chunk-000/file-000.parquet',filters=[('episode_index','in',[353,372])]).to_pylist()}
selection={353:[0,119,149,210,250,290,326,390],372:[0,148,176,230,280,320,354,415]};stages=['initial','pregrasp','lifted','transport','hover','descent','release','return'];cases=[];checks=[]
for ep,frames in selection.items():
 cfg=json.load(open(B/f'ep{ep}/config.json'));e=SO101Environment(B/f'ep{ep}/scene.xml',cfg);m=e.model;d=e.data;seg=mujoco.Renderer(m,480,640);seg.enable_segmentation_rendering();opt=mujoco.MjvOption();opt.geomgroup[:]=0;opt.geomgroup[2]=1
 ids={}
 for name,mesh in [('fixed','wrist_roll_follower_so101_v1'),('moving','moving_jaw_so101_v1')]:ids[name]=next(g for g in range(m.ngeom) if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g]==2 and mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_MESH,int(m.geom_dataid[g]))==mesh)
 groups=m.geom_group.copy();cid=e.id('camera','wrist');parent=int(m.cam_bodyid[cid]);bodyfixed=int(m.geom_bodyid[ids['fixed']]);initcam=m.cam_quat[cid].copy()
 def masks(cam='wrist'):
  keep=m.geom_group.copy();m.geom_group[:]=5
  for g in ids.values():m.geom_group[g]=2
  seg.update_scene(d,camera=cam,scene_option=opt);arr=seg.render().copy();m.geom_group[:]=keep
  return {n:(arr[:,:,0]==g)&(arr[:,:,1]==mujoco.mjtObj.mjOBJ_GEOM) for n,g in ids.items()}
 for f,stage in zip(frames,stages):
  state=np.array(raw[ep,f]['observation.state']);e.reset(state,cfg['initial_blocks']);camlocal=d.xmat[parent].reshape(3,3).T@(d.cam_xpos[cid]-d.xpos[parent]);rotlocal=d.xmat[parent].reshape(3,3).T@d.cam_xmat[cid].reshape(3,3);base_masks=masks();np.savez_compressed(P/f'ep{ep}_f{f}_masks.npz',**base_masks)
  rec={'episode':ep,'frame':f,'stage':stage,'state':state.tolist(),'action':raw[ep,f]['action'],'roundtrip_max_native_error':float(np.max(np.abs(e.state()-state))),'wrist_camera_parent':mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,parent),'fixed_mesh_parent':mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,bodyfixed),'camera_local_position':camlocal.tolist(),'camera_local_rotation':rotlocal.tolist()}
  for cam in ['top','wrist']:
   key='videos/observation.images.'+cam;r=meta[ep];path=D/f'videos/observation.images.{cam}'/f"chunk-{int(r[key+'/chunk_index']):03d}"/f"file-{int(r[key+'/file_index']):03d}.mp4";ts=float(r[key+'/from_timestamp'])+f/30
   proc=subprocess.run(['ffmpeg','-v','error','-ss',str(ts),'-c:v','libdav1d','-i',str(path),'-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True,check=True);real=np.frombuffer(proc.stdout,np.uint8).reshape(480,640,3).copy();save(f'ep{ep}_f{f}_real_{cam}.png',real)
   # Remove block visual geometry only; recorded joint state, camera, meshes unchanged. No physics step.
   m.geom_group[:]=groups
   for color in e.block_joints:m.geom_group[e.id('geom',f'block_{color}_geom')]=5
   rgbopt=mujoco.MjvOption();rgbopt.geomgroup[5]=0;e.renderer.update_scene(d,camera=cam,scene_option=rgbopt);sim=e.renderer.render().copy();m.geom_group[:]=groups
   if cam=='wrist':sim=response(sim)
   save(f'ep{ep}_f{f}_sim_{cam}.png',sim);overlay=cv2.addWeighted(real,.5,sim,.5,0);save(f'ep{ep}_f{f}_overlay_{cam}.png',overlay)
   if cam=='wrist':
    contours=real.copy()
    for name,color in [('fixed',(0,255,255)),('moving',(255,220,0))]:
     cnt,_=cv2.findContours(base_masks[name].astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(contours,cnt,-1,color,2)
    save(f'ep{ep}_f{f}_contours_wrist.png',contours)
   rec[cam+'_timestamp_s']=ts
  # Alter arm axes individually: should not move the finger relative to its wrist camera.
  if stage in ['initial','lifted','release']:
   for j in range(6):
    v=state.copy();v[j]+=5;e.set_pose(v);new=masks();checks.append({'episode':ep,'frame':f,'perturb_joint':j,'delta_native':5,'fixed_changed_pixels':int(np.count_nonzero(new['fixed']!=base_masks['fixed'])),'moving_changed_pixels':int(np.count_nonzero(new['moving']!=base_masks['moving']))})
   e.set_pose(state)
  cases.append(rec);print(ep,f,stage,flush=True)
 seg.close();e.close()
write('cases.json',cases);write('sensitivity.json',checks)
write('protocol.json',{'purpose':'Isolate gripper geometry with exact recorded observation.state, not action. No physical dynamics or policy inference.','source':str(B),'poses':'2episodes x8 stages; historical reused scenes, not independent validation','blocks':'Hidden only in simulated render; real occluded finger edges are not measurable; never count hidden edges as mismatch.','sensitivity':'Each native axis+5 independently atinitial/lifted/release, camera-relative silhouette pixel changes. First5 native degrees;gripper native0..100, notdegrees.','limits':'CAD/mount/lens geometry not uniquely identifiable from image silhouettes; static state comparison removes servo tracking error but not calibration error. Top camera locked. No production edits.'})
write('source_hashes.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [B/'wrist_response.json',*[B/f'ep{ep}'/n for ep in selection for n in ['scene.xml','config.json']]]})
for ep,frames in selection.items():
 for cam in ['top','wrist']:
  tiles=[]
  for f,stage in zip(frames,stages):
   row=[]
   for kind in ['real','sim','contours' if cam=='wrist' else 'overlay']:
    im=cv2.imread(str(P/f'ep{ep}_f{f}_{kind}_{cam}.png'));im=cv2.resize(im,(320,240));cv2.putText(im,f'{ep}:{f} {stage} {kind}',(4,20),0,.45,(0,0,0),3);cv2.putText(im,f'{ep}:{f} {stage} {kind}',(4,20),0,.45,(255,255,255),1);row.append(im)
   tiles.append(np.hstack(row))
  cv2.imwrite(str(P/f'ep{ep}_{cam}_sheet.jpg'),np.vstack(tiles))
(P/'scripts').mkdir();shutil.copy2('/tmp/so101_gripper_isolation.py',P/'scripts/so101_gripper_isolation.py');print('DONE',flush=True)
