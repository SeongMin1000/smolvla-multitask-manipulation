import json,subprocess,shutil
from pathlib import Path
import numpy as np,cv2,pyarrow.parquet as pq,mujoco
from lerobot.grad_project.simulation.environment import SO101Environment
P=Path('var/sim/unloaded_jaw_audit_20261113');B=P.parent/'joint_wrist_bundle_fixedmasks_20261113';D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017')
raw=pq.read_table(D/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','action','observation.state'],filters=[('episode_index','in',[353,372])]).to_pylist();meta={r['episode_index']:r for r in pq.read_table(D/'meta/episodes/chunk-000/file-000.parquet',filters=[('episode_index','in',[353,372])]).to_pylist()};cases=[]
for ep in [353,372]:
 rows=sorted([r for r in raw if r['episode_index']==ep],key=lambda r:r['frame_index']);last=len(rows);start=last-65;key='videos/observation.images.wrist';m=meta[ep];path=D/key/f"chunk-{int(m[key+'/chunk_index']):03d}"/f"file-{int(m[key+'/file_index']):03d}.mp4";ts=float(m[key+'/from_timestamp'])+start/30
 proc=subprocess.run(['ffmpeg','-v','error','-ss',f'{max(ts-1e-6,0):.9f}','-c:v','libdav1d','-i',str(path),'-frames:v','65','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True,check=True);frames=np.frombuffer(proc.stdout,np.uint8).reshape(65,480,640,3).copy();np.savez_compressed(P/f'ep{ep}_unloaded_sequence.npz',frames=frames,start=start)
 cfg=json.loads((B/f'ep{ep}/config.json').read_text());env=SO101Environment(B/f'ep{ep}/scene.xml',cfg);seg=mujoco.Renderer(env.model,480,640);seg.enable_segmentation_rendering();opt=mujoco.MjvOption();opt.geomgroup[:]=0;opt.geomgroup[2]=1
 ids={}
 for name,mesh in [('fixed','wrist_roll_follower_so101_v1'),('moving','moving_jaw_so101_v1')]:ids[name]=next(g for g in range(env.model.ngeom) if env.model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and env.model.geom_group[g]==2 and mujoco.mj_id2name(env.model,mujoco.mjtObj.mjOBJ_MESH,int(env.model.geom_dataid[g]))==mesh)
 keep=env.model.geom_group.copy();env.model.geom_group[:]=5
 for g in ids.values():env.model.geom_group[g]=2
 q=np.array([r['observation.state'][5] for r in rows]);available=np.arange(last-38,last);selected=sorted(set(int(available[np.argmin(abs(q[available]-target))]) for target in [0,3,5,8,12,16,20,24,28]))
 tiles=[]
 for f in selected:
  r=rows[f];im=frames[f-start];state=np.array(r['observation.state']);env.set_pose(state);seg.update_scene(env.data,camera='wrist',scene_option=opt);arr=seg.render();masks={name:((arr[:,:,0]==g)&(arr[:,:,1]==mujoco.mjtObj.mjOBJ_GEOM)) for name,g in ids.items()};np.savez_compressed(P/f'ep{ep}_f{f}_sim_masks.npz',**masks);cv2.imwrite(str(P/f'ep{ep}_f{f}_unloaded_real.png'),cv2.cvtColor(im,cv2.COLOR_RGB2BGR));overlay=im.copy()
  for name,col in [('fixed',(0,255,255)),('moving',(0,255,0))]:
   cnt,_=cv2.findContours(masks[name].astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(overlay,cnt,-1,col,2)
  cv2.imwrite(str(P/f'ep{ep}_f{f}_baseline_contours.png'),cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR));tile=cv2.resize(cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR),(320,240));tile=np.vstack([np.full((28,320,3),245,np.uint8),tile]);cv2.putText(tile,f'{ep}:{f} q{q[f]:.2f} cmd{r["action"][5]:.2f}',(4,20),0,.5,(0,0,0),1);tiles.append(tile);cases.append({'episode':ep,'frame':f,'state':r['observation.state'],'action':r['action'],'source':str(B/f'ep{ep}'),'selection':'terminal closing sequence; visually review unloaded status'})
 while len(tiles)%3:tiles.append(np.zeros_like(tiles[0]))
 cv2.imwrite(str(P/f'ep{ep}_unloaded_contours_sheet.jpg'),np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)]));env.model.geom_group[:]=keep;seg.close();env.close();print(ep,selected,flush=True)
(P/'unloaded_cases.json').write_text(json.dumps(cases,indent=2));(P/'scripts').mkdir(exist_ok=True)
for f in ['/tmp/so101_unloaded_inventory.py',__file__]:shutil.copy2(f,P/'scripts'/Path(f).name)
