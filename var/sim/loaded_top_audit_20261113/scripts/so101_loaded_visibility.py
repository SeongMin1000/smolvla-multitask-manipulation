import json,shutil
from pathlib import Path
import numpy as np,cv2,mujoco,pyarrow.parquet as pq
from lerobot.grad_project.simulation.environment import SO101Environment
P=Path('var/sim/loaded_top_audit_20261113');B=P.parent/'joint_wrist_bundle_fixedmasks_20261113';D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017');rows=pq.read_table(D/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','observation.state','action'],filters=[('episode_index','in',[20,400])]).to_pylist();raw={(r['episode_index'],r['frame_index']):r for r in rows};out=[]
for ep,event in [(20,489),(400,541)]:
 cfg=json.loads((B/'ep353/config.json').read_text());e=SO101Environment(B/'ep353/scene.xml',cfg);m=e.model;d=e.data;seg=mujoco.Renderer(m,480,640);seg.enable_segmentation_rendering();opt=mujoco.MjvOption();opt.geomgroup[:]=0;opt.geomgroup[2]=1;ids={}
 for name,mesh in [('fixed','wrist_roll_follower_so101_v1'),('moving','moving_jaw_so101_v1')]:ids[name]=next(g for g in range(m.ngeom) if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g]==2 and mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_MESH,int(m.geom_dataid[g]))==mesh)
 m.geom_group[:]=5
 for g in ids.values():m.geom_group[g]=2
 states=[np.array(raw[ep,event+off]['observation.state']) for off in [-5,15]];delta=states[1][5]-states[0][5];cam=e.id('camera','top');focal=240/np.tan(np.deg2rad(m.cam_fovy[cam])/2)
 def project(xyz):
  a=(xyz-d.cam_xpos[cam])@d.cam_xmat[cam].reshape(3,3);return np.c_[320+focal*a[:,0]/(-a[:,2]),240-focal*a[:,1]/(-a[:,2])]
 def positions():
  g=ids['moving'];mesh=int(m.geom_dataid[g]);v=m.mesh_vert[int(m.mesh_vertadr[mesh]):int(m.mesh_vertadr[mesh]+m.mesh_vertnum[mesh])];w=v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g];pad=d.geom_xpos[e.id('geom','moving_pad')].copy();return project(w),pad,project(pad.reshape(1,3))[0]
 images=[];pos=[]
 for k in range(2):
  st=states[0].copy();st[5]+=k*delta;e.set_pose(st);seg.update_scene(d,camera='top',scene_option=opt);a=seg.render();im=cv2.imread(str(P/f'screen_ep{ep}_f{event-5}.png'));im=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
  for name,col in [('fixed',(0,255,255)),('moving',(255,0,255))]:
   mask=((a[:,:,0]==ids[name])&(a[:,:,1]==mujoco.mjtObj.mjOBJ_GEOM)).astype('uint8');cnt,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(im,cnt,-1,col,1)
  cv2.imwrite(str(P/f'ep{ep}_sensitivity_{k}.png'),cv2.cvtColor(im,cv2.COLOR_RGB2BGR));pos.append(positions())
 vertex_motion=np.linalg.norm(pos[1][0]-pos[0][0],axis=1);out.append({'episode':ep,'event':event,'jaw_native_before':float(states[0][5]),'jaw_native_after':float(states[1][5]),'jaw_difference_native':float(delta),'first5_recorded_change_deg':(states[1][:5]-states[0][:5]).tolist(),'predicted_rigid_pad_center_motion_mm':float(np.linalg.norm(pos[1][1]-pos[0][1])*1000),'predicted_rigid_pad_center_top_motion_px':float(np.linalg.norm(pos[1][2]-pos[0][2])),'predicted_mesh_vertex_top_motion_max_px':float(vertex_motion.max()),'predicted_mesh_vertex_top_motion_median_px':float(np.median(vertex_motion)),'source_scene':str(B/'ep353/scene.xml'),'meaning':'Sensitivity only: same arm pose/camera with gripper change; not measured actual motion. Frozen353mapping/top assumed for20/400; overlay mismatch retained.'});seg.close();e.close()
(P/'sensitivity.json').write_text(json.dumps(out,indent=2));shutil.copy2(__file__,P/'scripts'/Path(__file__).name);print(json.dumps(out,indent=2))
