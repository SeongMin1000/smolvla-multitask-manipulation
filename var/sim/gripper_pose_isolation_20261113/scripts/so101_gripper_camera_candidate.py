import json,copy,xml.etree.ElementTree as ET,shutil
from pathlib import Path
import cv2,numpy as np,mujoco
from lerobot.grad_project.simulation.environment import SO101Environment
P=Path('/home/eslab/lerobot/var/sim/gripper_pose_isolation_20261113');B=P.parent/'joint_wrist_bundle_fixedmasks_20261113';out=P/'shared_camera_ep372';out.mkdir(exist_ok=True)
a=json.load(open(B/'ep353/config.json'));b=json.load(open(B/'ep372/config.json'));cfg=copy.deepcopy(b);cfg['cameras']['wrist']=copy.deepcopy(a['cameras']['wrist']);cfg['diagnostic_status']='Only camera mount/FOV copied from353 to372. Not promoted.';(out/'config.json').write_text(json.dumps(cfg,indent=2));tree=ET.parse(B/'ep372/scene.xml');target=tree.find(".//camera[@name='wrist']");source=ET.parse(B/'ep353/scene.xml').find(".//camera[@name='wrist']");target.attrib.clear();target.attrib.update(source.attrib);tree.write(out/'scene.xml',encoding='unicode')
profile=json.load(open(B/'wrist_response.json'));yy,xx=np.mgrid[:480,:640];x=(xx-320)/320;y=(yy-240)/240;feat=np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],-1);gain=np.clip(np.exp(feat@np.array(profile['gain_log_polynomial_RGB'])),*profile['gain_clip']);lut=np.array(profile['RGB_LUT'])
def response(im):
 z=np.clip(im*gain,0,255).astype('uint8');z=np.stack([lut[z[:,:,ch],ch] for ch in range(3)],-1);return np.clip(cv2.GaussianBlur(z.astype('float32'),(0,0),profile['blur_sigma_px']),0,255).astype('uint8')
e=SO101Environment(out/'scene.xml',cfg);old=SO101Environment(B/'ep372/scene.xml',b);r=mujoco.Renderer(e.model,480,640);r.enable_segmentation_rendering();g=next(g for g in range(e.model.ngeom) if e.model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and e.model.geom_group[g]==2 and mujoco.mj_id2name(e.model,mujoco.mjtObj.mjOBJ_MESH,int(e.model.geom_dataid[g]))=='wrist_roll_follower_so101_v1');groups=e.model.geom_group.copy();opt=mujoco.MjvOption();opt.geomgroup[5]=0;rows=[];tiles=[]
for c in json.load(open(P/'cases.json')):
 if c['episode']!=372:continue
 f=c['frame'];e.reset(c['state'],cfg['initial_blocks']);old.reset(c['state'],b['initial_blocks']);topdiff=int(np.count_nonzero(e.image('top')!=old.image('top')));assert topdiff==0
 for color in e.block_joints:e.model.geom_group[e.id('geom',f'block_{color}_geom')]=5
 e.renderer.update_scene(e.data,camera='wrist',scene_option=opt);im=response(e.renderer.render().copy());cv2.imwrite(str(P/f'ep372_f{f}_shared_wrist.png'),cv2.cvtColor(im,cv2.COLOR_RGB2BGR));e.model.geom_group[:]=5;e.model.geom_group[g]=2;r.update_scene(e.data,camera='wrist',scene_option=opt);seg=r.render();m=(seg[:,:,0]==g)&(seg[:,:,1]==mujoco.mjtObj.mjOBJ_GEOM);e.model.geom_group[:]=groups
 real=cv2.imread(str(P/f'ep372_f{f}_real_fixed_mask.png'),0)>0;diff=[]
 for xx in range(80,261):
  aa=np.flatnonzero(real[:,xx]);bb=np.flatnonzero(m[:,xx])
  if len(aa) and len(bb) and 100<aa[0]<400 and 100<bb[0]<400:diff.append(float(aa[0]-bb[0]))
 tip=int(np.where(m)[0].min());rows.append({'frame':f,'stage':c['stage'],'top_changed_pixels':topdiff,'shared_camera_fixed_tip_y':tip,'shared_camera_outer_median_signed_dy':float(np.median(diff)),'shared_camera_outer_median_abs_dy':float(np.median(abs(np.array(diff))))})
 realim=cv2.imread(str(P/f'ep372_f{f}_real_wrist.png'));oldim=cv2.imread(str(P/f'ep372_f{f}_sim_wrist.png'));newim=cv2.cvtColor(im,cv2.COLOR_RGB2BGR);row=[]
 for label,v in [('real',realim),('before',oldim),('shared mount',newim)]:
  v=cv2.resize(v,(320,240));cv2.putText(v,f'{f} {label}',(4,20),0,.5,(0,0,0),3);cv2.putText(v,f'{f} {label}',(4,20),0,.5,(255,255,255),1);row.append(v)
 tiles.append(np.hstack(row))
physical={k:float(np.max(np.abs(getattr(e.model,k)-getattr(old.model,k)))) for k in ['body_pos','body_quat','jnt_pos','jnt_axis','jnt_range','geom_pos','geom_quat','geom_size','geom_friction','actuator_gainprm','actuator_biasprm','actuator_ctrlrange']};assert max(physical.values())==0
(P/'shared_camera_verification.json').write_text(json.dumps({'physical_array_max_changes':physical,'frames':rows},indent=2));cv2.imwrite(str(P/'ep372_shared_camera_comparison.jpg'),np.vstack(tiles));r.close();e.close();old.close();shutil.copy2('/tmp/so101_gripper_camera_candidate.py',P/'scripts/so101_gripper_camera_candidate.py');print(json.dumps(rows),flush=True)
