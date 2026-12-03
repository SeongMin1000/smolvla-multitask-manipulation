import json,shutil,subprocess
from pathlib import Path
import numpy as np,cv2,mujoco,pyarrow.parquet as pq
from lerobot.grad_project.simulation.environment import SO101Environment
P=Path('var/sim/unloaded_jaw_audit_20261113');B=P.parent/'joint_wrist_bundle_fixedmasks_20261113';D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017');summary=json.loads((P/'gap_probe.json').read_text());curves=json.loads((P/'gap_curve.json').read_text());raw=pq.read_table(D/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','observation.state','action'],filters=[('episode_index','in',[353,372])]).to_pylist();raw={(r['episode_index'],r['frame_index']):r for r in raw};stats=[]
for ep in [353,372]:
 curve=curves[str(ep)];rr=[r for r in summary['records'] if r['episode']==ep]
 def pred(q):return float(np.interp(q,[r['q'] for r in curve],[r['gap_px'] for r in curve]))
 timechecks=[{'past_state_frames':l,'mean_absolute_gap_error_px':float(np.mean([abs(pred(r['lagged_state_q'][str(l)])-r['real_metric']['gap_px']) for r in rr]))} for l in range(4)]
 cfg=json.loads((B/f'ep{ep}/config.json').read_text());e=SO101Environment(B/f'ep{ep}/scene.xml',cfg);seg=mujoco.Renderer(e.model,480,640);seg.enable_segmentation_rendering();opt=mujoco.MjvOption();opt.geomgroup[:]=0;opt.geomgroup[2]=1;gid=next(g for g in range(e.model.ngeom) if e.model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and e.model.geom_group[g]==2 and mujoco.mj_id2name(e.model,mujoco.mjtObj.mjOBJ_MESH,int(e.model.geom_dataid[g]))=='moving_jaw_so101_v1');e.model.geom_group[:]=5;e.model.geom_group[gid]=2
 for rec in [rr[0],rr[-1]]:
  f=rec['frame'];im=cv2.imread(str(P/f'ep{ep}_f{f}_unloaded_real.png'));overlay=im.copy()
  for delta,color in [(0,(0,255,0)),(2.381652355,(255,0,255))]:
   state=np.array(rec['state']);state[5]+=delta;e.set_pose(state);seg.update_scene(e.data,camera='wrist',scene_option=opt);a=seg.render();mask=((a[:,:,0]==gid)&(a[:,:,1]==mujoco.mjtObj.mjOBJ_GEOM)).astype('uint8');cnt,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(overlay,cnt,-1,color,2)
  cv2.imwrite(str(P/f'ep{ep}_f{f}_offset_check.png'),overlay)
 seg.close();e.close()
 # Isolated unloaded motor replay: actual jaw targets, arm held at final return pose, blocks far away.
 e=SO101Environment(B/f'ep{ep}/scene.xml',cfg,render=False);start=1941 if ep==353 else 1968;end=1973 if ep==353 else 2003;state=np.array(raw[ep,end]['observation.state']);state[5]=raw[ep,start]['observation.state'][5];blocks={k:{'position':[5+i*.1,5,.01],'yaw_rad':0} for i,k in enumerate(e.block_joints)};e.reset(state,blocks);trace=[]
 for f in range(start,end+1):
  cmd=state.copy();cmd[5]=raw[ep,f]['action'][5];before=e.state()[5];after=e.step(cmd)[5];trace.append({'frame':f,'command':float(cmd[5]),'real_state':raw[ep,f]['observation.state'][5],'sim_before':float(before),'sim_after':float(after),'ncon':int(e.data.ncon),'finger_contacts':[[mujoco.mj_id2name(e.model,mujoco.mjtObj.mjOBJ_GEOM,int(c.geom1)),mujoco.mj_id2name(e.model,mujoco.mjtObj.mjOBJ_GEOM,int(c.geom2))] for c in e.data.contact[:e.data.ncon] if any((mujoco.mj_id2name(e.model,mujoco.mjtObj.mjOBJ_GEOM,int(g)) or '').startswith(('fixed_pad','moving_pad')) for g in [c.geom1,c.geom2])]})
 e.close();(P/f'ep{ep}_unloaded_servo.json').write_text(json.dumps(trace,indent=2));r=rr[-1];stats.append({'episode':ep,'lag_only_gap_comparison':timechecks,'near_closed':{'frame':r['frame'],'state':r['state'][5],'real_gap_px':r['real_metric']['gap_px'],'baseline_gap_px':r['sim_metric']['gap_px'],'prior_loaded_fit_offset_gap_px':pred(r['state'][5]+2.381652355)},'isolated_unloaded_servo':{'start':start,'end':end,'mean_abs_error_sim_before_vs_real':float(np.mean([abs(t['sim_before']-t['real_state']) for t in trace])),'mean_abs_error_sim_after_vs_real':float(np.mean([abs(t['sim_after']-t['real_state']) for t in trace])),'last':trace[-1],'max_contact_count':max(t['ncon'] for t in trace),'protocol':'Only jaw command replay; first5held at recorded final pose; blocks relocated5m away. Baseline motor gains, force, timestep unchanged. Before/after brackets unknown intra-frame hardware timing.'}})
 # Original real closing sequence with recorded q, no simulation injected.
 d=np.load(P/f'ep{ep}_unloaded_sequence.npz');frames=d['frames'];f0=int(d['start']);writer=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x520','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(P/f'ep{ep}_unloaded_real.mp4')],stdin=subprocess.PIPE)
 for f in range(start,end+1):
  im=np.vstack([frames[f-f0],np.full((40,640,3),245,np.uint8)]);r=raw[ep,f];cv2.putText(im,f'ep{ep} frame{f} command={r["action"][5]:.2f} state={r["observation.state"][5]:.2f}',(5,506),0,.55,(0,0,0),1);writer.stdin.write(im.tobytes())
 writer.stdin.close();assert writer.wait()==0
(P/'verification.json').write_text(json.dumps(stats,indent=2));shutil.copy2(__file__,P/'scripts'/Path(__file__).name);print(json.dumps(stats,indent=2))
