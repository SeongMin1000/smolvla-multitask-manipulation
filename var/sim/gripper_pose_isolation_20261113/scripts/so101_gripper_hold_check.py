import json,shutil
from pathlib import Path
import numpy as np,mujoco
from lerobot.grad_project.simulation.environment import SO101Environment
P=Path('/home/eslab/lerobot/var/sim/gripper_pose_isolation_20261113');F=P.parent/'postgrasp_fork_20261113';folder=P/'shared_camera_ep372';cfg=json.load(open(folder/'config.json'));record=json.load(open(P/'ep372_shared_camera_rollout_trace.json'));fork=np.load(F/'ep372_fork.npz');rows=[]
for mode in ['original_commands','same_arm_gripper_zero']:
 e=SO101Environment(folder/'scene.xml',cfg,render=False);mujoco.mj_setState(e.model,e.data,fork['integration_state'],mujoco.mjtState.mjSTATE_INTEGRATION);mujoco.mj_forward(e.model,e.data);trace=[]
 for i,r in enumerate(record[:90]):
  cmd=np.array(r['command']);
  if mode=='same_arm_gripper_zero':cmd[5]=0
  e.step(cmd);both=set();dist=[]
  for c in e.data.contact[:e.data.ncon]:
   if c.dist>.0005:continue
   ns=[mujoco.mj_id2name(e.model,mujoco.mjtObj.mjOBJ_GEOM,int(g)) or '' for g in [c.geom1,c.geom2]]
   if 'block_red_geom' in ns:
    for n in ns:
     if n.startswith('fixed_pad'):both.add('fixed')
     if n.startswith('moving_pad'):both.add('moving')
  trace.append({'t':(i+1)/30,'red':e.block_positions()['red'].tolist(),'jaw_command':float(cmd[5]),'jaw_state':float(e.state()[5]),'bilateral':len(both)==2,'any_finger':bool(both)})
 lost=next((r for i,r in enumerate(trace[:-5]) if not any(x['any_finger'] for x in trace[i:i+5])),None);row={'mode':mode,'first_loss_contact_s':None if lost is None else lost['t'],'red_height_at3s_mm':trace[-1]['red'][2]*1000,'bilateral_at3s':trace[-1]['bilateral'],'jaw_command_at_first_loss':None if lost is None else lost['jaw_command']};rows.append(row);(P/f'hold_check_{mode}.json').write_text(json.dumps(trace));e.close()
(P/'hold_check_summary.json').write_text(json.dumps({'results':rows,'interpretation':'Diagnostic counterfactual ONLY: same cachedfirst5commands, overridejaw0 for3seconds. Not policyrolloutsuccess or justified deployment controller. No global gain/friction/camera changes.'},indent=2));shutil.copy2('/tmp/so101_gripper_hold_check.py',P/'scripts/so101_gripper_hold_check.py');print(json.dumps(rows))
