import json,shutil
from pathlib import Path
import numpy as np,cv2,mujoco,pyarrow.parquet as pq
from lerobot.grad_project.simulation.environment import SO101Environment
P=Path('var/sim/unloaded_jaw_audit_20261113');B=P.parent/'joint_wrist_bundle_fixedmasks_20261113';D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017');cases=json.loads((P/'unloaded_cases.json').read_text());raw=pq.read_table(D/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','observation.state','action'],filters=[('episode_index','in',[353,372])]).to_pylist();raw={(r['episode_index'],r['frame_index']):r for r in raw}
def measure(fixed,moving):
 yy,xx=np.where(fixed);tip=int(yy.min());gaps=[];positions=[]
 for y in range(tip+20,tip+51):
  a=np.where(fixed[y])[0];b=np.where(moving[y])[0]
  if len(a)>3 and len(b)>3:gaps.append(float(b.min()-a.max()));positions.append([int(a.max()),int(b.min()),y])
 return {'fixed_tip_y':tip,'gap_px':float(np.median(gaps)) if len(gaps)>=15 else None,'valid_rows':len(gaps),'row_samples':positions}
records=[];curves={}
for ep in [353,372]:
 cfg=json.loads((B/f'ep{ep}/config.json').read_text());env=SO101Environment(B/f'ep{ep}/scene.xml',cfg);m=env.model;seg=mujoco.Renderer(m,480,640);seg.enable_segmentation_rendering();opt=mujoco.MjvOption();opt.geomgroup[:]=0;opt.geomgroup[2]=1;ids={}
 for name,mesh in [('fixed','wrist_roll_follower_so101_v1'),('moving','moving_jaw_so101_v1')]:ids[name]=next(g for g in range(m.ngeom) if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g]==2 and mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_MESH,int(m.geom_dataid[g]))==mesh)
 m.geom_group[:]=5
 for g in ids.values():m.geom_group[g]=2
 curve=[]
 for q in np.arange(-3,30.001,.25):
  state=np.array(cfg['initial_state']);state[5]=q;env.set_pose(state);seg.update_scene(env.data,camera='wrist',scene_option=opt);a=seg.render();mm={name:((a[:,:,0]==g)&(a[:,:,1]==mujoco.mjtObj.mjOBJ_GEOM)) for name,g in ids.items()};metric=measure(mm['fixed'],mm['moving']);curve.append({'q':float(q),**metric})
 curves[ep]=curve;seg.close();env.close();print('rendered',ep,flush=True)
 for r in [r for r in cases if r['episode']==ep]:
  f=r['frame'];real=np.load(P/f'ep{ep}_f{f}_real_masks.npz');sim=np.load(P/f'ep{ep}_f{f}_sim_masks.npz');a=measure(real['fixed'],real['moving']);b=measure(sim['fixed'],sim['moving']);rec={**r,'real_metric':a,'sim_metric':b,'lagged_state_q':{str(lag):raw[ep,f-lag]['observation.state'][5] for lag in range(4)}};records.append(rec)
  im=cv2.imread(str(P/f'ep{ep}_f{f}_unloaded_real.png'))
  for x0,x1,y in a['row_samples'][::5]:cv2.line(im,(x0,y),(x1,y),(0,255,255),1)
  cv2.imwrite(str(P/f'ep{ep}_f{f}_gap_measurement.png'),im)
# Fit visual opening only; q offset and camera/video latency remain confounded.
valid=[r for r in records if r['real_metric']['gap_px'] is not None and r['sim_metric']['gap_px'] is not None and r['state'][5]<22]
for ep in curves:curves[ep]=[r for r in curves[ep] if r['gap_px'] is not None]
def predict(ep,q):
 c=curves[ep];return float(np.interp(q,[v['q'] for v in c],[v['gap_px'] for v in c]))
for r in valid:
 c=curves[r['episode']];g=r['real_metric']['gap_px'];r['effective_q_from_image']=float(np.interp(g,[v['gap_px'] for v in c],[v['q'] for v in c]));r['effective_q_minus_recorded']=r['effective_q_from_image']-r['state'][5]
fits=[]
for group in ['shared',353,372]:
 rr=valid if group=='shared' else [r for r in valid if r['episode']==group]
 for lag in range(4):
  for delta in np.arange(-3,3.001,.05):
   errors=[predict(r['episode'],r['lagged_state_q'][str(lag)]+delta)-r['real_metric']['gap_px'] for r in rr];fits.append({'group':group,'lag_frames':lag,'delta_native':float(delta),'mae_px':float(np.mean(np.abs(errors))),'rmse_px':float(np.sqrt(np.mean(np.square(errors))))})
summary={'measurement':'Median horizontal opening over31rows,20..50px below fixed-finger tip; camera-dependent 2D proxy, not physical aperture in mm. Only unloaded terminal sequence.','records':valid,'best_per_group_lag':[min([v for v in fits if v['group']==g and v['lag_frames']==l],key=lambda v:v['mae_px']) for g in ['shared',353,372] for l in range(4)],'baseline_per_episode':{str(ep):float(np.mean([abs(r['sim_metric']['gap_px']-r['real_metric']['gap_px']) for r in valid if r['episode']==ep])) for ep in [353,372]}}
(P/'gap_probe.json').write_text(json.dumps(summary,indent=2));(P/'gap_curve.json').write_text(json.dumps(curves,indent=2));(P/'all_gap_cases.json').write_text(json.dumps(records,indent=2));shutil.copy2(__file__,P/'scripts'/Path(__file__).name);shutil.copy2('/tmp/so101_unloaded_mask.py',P/'scripts/so101_unloaded_mask.py');print(json.dumps({k:v for k,v in summary.items() if k!='records'},indent=2));print([(r['episode'],r['frame'],round(r['state'][5],3),r['real_metric']['gap_px'],r['sim_metric']['gap_px'],round(r['effective_q_minus_recorded'],3)) for r in valid])
