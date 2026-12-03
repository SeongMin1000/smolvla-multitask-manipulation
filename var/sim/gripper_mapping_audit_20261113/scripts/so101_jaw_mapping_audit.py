import json,copy,hashlib,shutil
from pathlib import Path
import numpy as np,pyarrow.parquet as pq,mujoco
from lerobot.grad_project.simulation.environment import SO101Environment
from lerobot.grad_project.simulation.calibration import MotorUnits
P=Path('/home/eslab/lerobot/var/sim/gripper_mapping_audit_20261113');P.mkdir(exist_ok=False);B=P.parent/'joint_wrist_bundle_fixedmasks_20261113';F=P.parent/'postgrasp_fork_20261113';D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017');episodes=[0,20,48,353,372,400];rows=pq.read_table(D/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','observation.state','action'],filters=[('episode_index','in',episodes)]).to_pylist();raw={ep:sorted([r for r in rows if r['episode_index']==ep],key=lambda r:r['frame_index']) for ep in episodes}
def write(n,x):(P/n).write_text(json.dumps(x,indent=2))
segments=[]
for ep in episodes:
 a=np.array([r['action'][5] for r in raw[ep]]);s=np.array([r['observation.state'][5] for r in raw[ep]]);low=(a<1)&(s>10)&(s<40);edges=np.flatnonzero(np.diff(np.r_[False,low,False]));lastend=-1
 for start,end in zip(edges[::2],edges[1::2]):
  if end-start<15 or start<lastend:continue
  openix=np.flatnonzero(a[end:]>35);stop=end+int(openix[0]) if len(openix) else min(end+180,len(a));hold=np.arange(min(end+10,stop),stop);hold=hold[(a[hold]>15)&(a[hold]<30)]
  if len(hold)<20:continue
  strong=np.arange(max(start,end-15),end);lastend=stop
  rec={'episode':ep,'strong_start':int(start),'strong_end':int(end),'strong_state_median':float(np.median(s[strong])),'strong_command_median':float(np.median(a[strong])),'hold_start':int(hold[0]),'hold_end':int(hold[-1]),'hold_samples':len(hold),'hold_state_median':float(np.median(s[hold])),'hold_command_median':float(np.median(a[hold])),'state_change_native':float(np.median(s[hold])-np.median(s[strong])),'hold_command_minus_state':float(np.median(a[hold]-s[hold]))};segments.append(rec)
 np.savez_compressed(P/f'ep{ep}_real_jaw.npz',action=a,state=s)
write('real_segments.json',segments)
followers=json.load(open('/home/eslab/lerobot/project/config/calibration/robots/so_follower/follower.json'));cal=followers['gripper'];basecfg=json.load(open(B/'ep372/config.json'));span=(cal['range_max']-cal['range_min'])*2*np.pi/4095
write('conversion.json',{'follower_calibration':cal,'physical_encoder_span_rad':span,'simulation_jaw_mapping':basecfg['jaw_unit_mapping'],'slope_matches_saved_encoder_span':bool(np.isclose(span,basecfg['jaw_unit_mapping'][1])),'formula':'q_sim_rad = closed_offset_rad + native_0_100 * span_rad /100; sameinverse forfeedback.','limits':'Savedcalibration maynotexactlymatchhistoricalrecording. -10degCADzeronotphysicalmeasurement. Differentleadernormboundsare expected; actionisfollowercommanddomain.'})
commands=[0,15,20,21,21.4,22,23,23.5,24,24.1,25,30,45];results=[];strong_reference={ep:next(r['strong_state_median'] for r in segments if r['episode']==ep) for ep in [353,372]}
def run(ep,cmd,offset_native=0):
 path=B/f'ep{ep}';cfg=json.load(open(path/'config.json'));e=SO101Environment(path/'scene.xml',cfg,render=False);e.units=MotorUnits(cfg['jaw_unit_mapping'][0]+offset_native*cfg['jaw_unit_mapping'][1]/100,cfg['jaw_unit_mapping'][1],tuple(cfg['joint_offsets_deg']));fork=np.load(F/f'ep{ep}_fork.npz');mujoco.mj_setState(e.model,e.data,fork['integration_state'],mujoco.mjtState.mjSTATE_INTEGRATION);mujoco.mj_forward(e.model,e.data);target=np.array(fork['native_state']);target[5]=cmd;trace=[];jid=e.id('joint','gripper');dof=e.model.jnt_dofadr[jid];aid=e.id('actuator','gripper')
 for i in range(30):
  e.step(target);forces={'fixed':0.,'moving':0.};cnt={'fixed':0,'moving':0}
  for j,c in enumerate(e.data.contact[:e.data.ncon]):
   ns=[mujoco.mj_id2name(e.model,mujoco.mjtObj.mjOBJ_GEOM,int(g)) or '' for g in [c.geom1,c.geom2]]
   if 'block_red_geom' not in ns:continue
   for side in forces:
    if any(n.startswith(side+'_pad') for n in ns):
     force=np.zeros(6);mujoco.mj_contactForce(e.model,e.data,j,force);forces[side]+=float(max(force[0],0));cnt[side]+=int(force[0]>.001)
  trace.append({'t':(i+1)/30,'state':float(e.state()[5]),'jaw_qrad':float(e.data.qpos[e.qpos_ids[5]]),'force_fixed_N':forces['fixed'],'force_moving_N':forces['moving'],'actuator_force_Nm':float(e.data.actuator_force[aid]),'red_z_mm':float(e.block_positions()['red'][2]*1000),'bilateral':all(v>0 for v in cnt.values())})
 last=trace[-6:];rec={'episode':ep,'command_native':cmd,'offset_native':offset_native,'feedback_native':float(np.median([r['state'] for r in last])),'mean_fixed_normal_N':float(np.mean([r['force_fixed_N'] for r in last])),'mean_moving_normal_N':float(np.mean([r['force_moving_N'] for r in last])),'mean_actuator_torque_Nm':float(np.mean([r['actuator_force_Nm'] for r in last])),'held_last6':all(r['bilateral'] and r['red_z_mm']>35 for r in last),'final_red_z_mm':trace[-1]['red_z_mm']};e.close();return rec,trace
base0=[]
for ep in [353,372]:
 r,t=run(ep,0);base0.append(r)
offset=float(np.mean([r['feedback_native']-strong_reference[r['episode']] for r in base0]));write('offset_candidate.json',{'delta_native':offset,'delta_closed_angle_deg':float(np.degrees(offset*basecfg['jaw_unit_mapping'][1]/100)),'fit':'Onlymatchaverage2realstrong-closefeedbacks tosimstrong-close;weakholdnotusedforfit','not_applied':True})
for mode,ofs in [('baseline',0),('offset_only',offset)]:
 for ep in [353,372]:
  for cmd in commands:
   r,t=run(ep,cmd,ofs);r['condition']=mode;results.append(r);write(f'{mode}_ep{ep}_cmd{cmd}.json',t)
  print(mode,ep,'finished',flush=True)
write('static_holding_sweep.json',results);write('protocol.json',{'real':'6historicalepisodes; automated strongclose->weakhold segments, not independentlyconfirmedcontacts. 353/372redvisuallycheckedearlier.','sim':'2naturalpostgraspforks;eachcommandfromidenticalfullphysicalstate;holdfirst5nativejointsconstant;1ssettle,reportlast.2s. Actualblockfreeandgravityenabled. No welds.','candidate':'oneglobaljawoffset fitted2strongclosepoints ONLY;testweakhold separately. Span/friction/contact/actuatorgainsunchanged. No runtime applied.','force_units':'simulatedcontactnormalN andactuatortorqueNm;notmeasuredrealgripforce','limits':'Not identifiable fromsingleblockcontactnativefeedback alone: contactdepth/tilt,structural compliance,servo response andencoderzero confounded.'});(P/'scripts').mkdir();shutil.copy2('/tmp/so101_jaw_mapping_audit.py',P/'scripts/so101_jaw_mapping_audit.py');print('DONE offset_native',offset,flush=True)
