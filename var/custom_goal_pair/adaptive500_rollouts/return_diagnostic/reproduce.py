import json,os
from pathlib import Path
import h5py,numpy as np
from lerobot.grad_project.simulation.five_block_goal_pair import make_env
root=Path('/mnt/sda1/lerobot_experiments/panda_adaptive500_expertonly_150k_20261120')
out=Path('/home/eslab/lerobot/var/custom_goal_pair/adaptive500_rollouts/return_diagnostic');out.mkdir(exist_ok=True)
m=json.loads((root/'split.json').read_text());allreports=[]
for folder,ei in [('rollout_train_125000',180),('rollout_train_125000',390),('rollout_125000',50)]:
 entry=next(e for e in m['episodes'] if e['episode_index']==ei)
 with h5py.File(Path(m['raw_source'])/entry['source_file']) as f:
  record=json.loads(f.attrs['record']);home=np.array(next(x['xyz'] for x in record['events'] if x['event']=='observe_pose'));initial=f['state'][0,:3]
 trace=json.loads((root/'train'/folder/f'trace_{ei:03d}.json').read_text())
 env=make_env(entry['task'],record['seed'],512,False,root/'train'/folder/f'config_{ei:03d}.json')
 try:
  env.set_episode_plan(record['episode_plan']);obs=env.reset();np.testing.assert_allclose(obs['robot0_eef_pos'],initial,atol=1e-6,rtol=0)
  rows=[];max_error=0.
  for row in trace:
   a=np.asarray(row['action'],dtype=np.float32);obs,*_=env.step(np.clip(a,-1,1));geo=env.geometry()
   err=max(np.linalg.norm(np.asarray(geo['positions'][c])-row['geometry']['positions'][c]) for c in env.order);max_error=max(err,max_error)
   rows.append(dict(step=row['step'],eef_xyz=obs['robot0_eef_pos'].tolist(),home_distance_mm=float(np.linalg.norm(obs['robot0_eef_pos']-home)*1000),gripper_qpos=obs['robot0_gripper_qpos'].tolist(),gripper_command=float(a[-1]),red_contact=bool(env.check_contact(env.robots[0].gripper,env.blocks['red'])),red_goal=geo[entry['task']+'_each'][0]))
  assert max_error<1e-5,('action replay diverged',ei,max_error)
  first=next((i for i,r in enumerate(rows) if r['red_goal']),None)
  after=[] if first is None else rows[first+1:]
  near=next((r['step']/20 for r in after if r['home_distance_mm']<=20),None)
  tail=rows[-400:];a=np.asarray([r['action'] for r in trace[-400:]])
  rep=dict(folder=folder,episode=ei,task=entry['task'],home_xyz=home.tolist(),replay_max_block_position_error_m=max_error,first_red_goal_s=None if first is None else first/20,first_after_red_within20mm_home_s=near,min_after_red_home_distance_mm=None if not after else min(r['home_distance_mm'] for r in after),late_median_home_distance_mm=float(np.median([r['home_distance_mm'] for r in tail])),late_close_command_fraction=float((a[:,-1]>0).mean()),late_red_contact_fraction=float(np.mean([r['red_contact'] for r in tail])),late_median_action=np.median(a,axis=0).tolist(),snapshots=[rows[min(len(rows)-1,int(sec*20))] for sec in [20,30,60,150]])
  (out/f'{folder}_{ei}_trace.json').write_text(json.dumps(rows));allreports.append(rep);(out/'summary.json').write_text(json.dumps(allreports,indent=2));print(json.dumps(rep),flush=True)
 finally:env.close()
