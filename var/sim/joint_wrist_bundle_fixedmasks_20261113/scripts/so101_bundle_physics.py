import json
from pathlib import Path
import numpy as np,mujoco,pyarrow.parquet as pq
from lerobot.grad_project.simulation.environment import SO101Environment
P=Path('var/sim/joint_wrist_bundle_fixedmasks_20261113');B=Path('var/sim/wrist_postgeometry_20261113');D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017');cases=json.load(open(P/'cases.json'));rows=pq.read_table(D/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','observation.state','action'],filters=[('episode_index','in',[353,372])]).to_pylist();raw={ep:sorted([r for r in rows if r['episode_index']==ep],key=lambda r:r['frame_index']) for ep in [353,372]};results=[];floor=[]
for ep in [353,372]:
 for mode,path in [('before',B/f'ep{ep}'),('after',P/f'ep{ep}')]:
  cfg=json.load(open(path/'config.json'));e=SO101Environment(path/'scene.xml',cfg,render=False);m,d=e.model,e.data;ini=next(c for c in cases if c['episode']==ep and c['stage']=='initial');e.reset(ini['state'],ini['blocks']);rr={'episode':ep,'condition':mode,'max_red_z_m':0,'lift_frames_gt3cm':0,'bilateral_contact_frames':0,'max_block_penetration_mm':0};trace=[]
  for f in range(450):
   e.step(raw[ep][f]['action']);p=e.block_positions()['red'];rr['max_red_z_m']=max(rr['max_red_z_m'],float(p[2]));rr['lift_frames_gt3cm']+=int(p[2]>.03);side=set()
   for c in d.contact[:d.ncon]:
    names=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(g)) or '' for g in [c.geom1,c.geom2]]
    if 'block_red_geom' in names:
     for n in names:
      if n.startswith(('fixed_pad','moving_pad')):side.add('fixed' if n.startswith('fixed') else 'moving');rr['max_block_penetration_mm']=max(rr['max_block_penetration_mm'],float(-c.dist*1000))
   rr['bilateral_contact_frames']+=int(len(side)==2);trace.append({'frame':f,'state':e.state().tolist(),'red_xyz':p.tolist()})
  rr['final_red_xyz']=e.block_positions()['red'].tolist();rr['goal_center_xy_error_mm']=float(np.linalg.norm(np.array(rr['final_red_xyz'][:2])-[.269635287782,-.005268642602])*1000);results.append(rr);(P/f'ep{ep}_{mode}_replay_trace.json').write_text(json.dumps(trace))
  if ep==353:
   mesh=[]
   for mn in ['wrist_roll_follower_so101_v1','moving_jaw_so101_v1']:
    g=next(g for g in range(m.ngeom) if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g]==2 and mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_MESH,int(m.geom_dataid[g]))==mn);mid=m.geom_dataid[g];mesh.append((g,m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]].copy()))
   tables=[e.id('geom',n) for n in ['table_collision','table_collision_left','table_collision_right']]
   for c in json.load(open('var/sim/multi_pickup_calibration_20261102/observations.json'))['frames']:
    e.set_pose(c['state']);dep=[]
    for g,v in mesh:
     w=v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g];ok=np.zeros(len(w),bool)
     for t in tables:ok|=np.all(abs(w[:,:2]-d.geom_xpos[t,:2])<=m.geom_size[t,:2],axis=1)
     dep.append(float(max(-w[ok,2].min(),0)*1000) if ok.any() else 0)
    floor.append({'episode':c['episode'],'color':c['color'],'condition':mode,'depth_mm':max(dep)})
  e.close();print(rr,flush=True)
(P/'physics_check.json').write_text(json.dumps({'recorded_action_replay':results,'floor30':floor,'summary':{tag:{'poses_gt2mm':sum(r['depth_mm']>2 for r in floor if r['condition']==tag),'mean_depth_mm':float(np.mean([r['depth_mm'] for r in floor if r['condition']==tag])),'max_depth_mm':max(r['depth_mm'] for r in floor if r['condition']==tag)} for tag in ['before','after']},'note':'Recorded action replay450steps/15s,not policy rollout. Native states preserved,physics continuous;no weld or imposedblockposeafterreset.'},indent=2));print('DONE')
