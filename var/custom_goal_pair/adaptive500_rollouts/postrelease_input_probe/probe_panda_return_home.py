import json
from pathlib import Path
import numpy as np, h5py, torch
from lerobot.grad_project.simulation.five_block_goal_pair import make_env
from lerobot.grad_project.simulation.collect_custom_goal_pair import state_vector,control
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors

folder=Path('var/custom_goal_pair/adaptive500_rollouts')
out=folder/'postrelease_input_probe'
cp=Path(json.loads((out/'complete.json').read_text())['checkpoint'])
root=cp.parents[3]
m=json.loads((root/'split.json').read_text())
p=SmolVLAPolicy.from_pretrained(str(cp)).float().cuda().eval()
pre,post=make_pre_post_processors(p.config,pretrained_path=str(cp))
results=[]
for ei in (180,390,50):
 e=next(x for x in m['episodes'] if x['episode_index']==ei)
 d=root/'train'/('rollout_train_125000' if e['split']=='train' else 'rollout_125000')
 old=json.loads((d/f'trace_{ei:03}.json').read_text())
 paired=json.loads((folder/f'chunk_tail_probe/paired/{ei}_n50_chunks.json').read_text())
 with h5py.File(Path(m['raw_source'])/e['source_file']) as f: rec=json.loads(f.attrs['record'])
 home=next(ev for ev in rec['events'] if ev['event']=='observe_pose')
 xyz=np.array(home['xyz']);rot=np.array(home['rotation'])
 for handoff in (False,True):
  env=make_env(e['task'],rec['seed'],512,True,d/f'config_{ei:03}.json')
  try:
   env.set_episode_plan(rec['episode_plan']); obs=env.reset()
   for cam in ('agentview','robot0_eye_in_hand'): env._observables[cam+'_image'].set_enabled(False)
   for a in [v['action'] for v in old[:600]]+paired[0]['actions']:
    obs,*_=env.step(np.clip(np.asarray(a,np.float32),-1,1))
   key=e['task']+'_each'
   assert env.geometry()[key][0],(ei,'red not placed')
   if handoff:
    for control_step in range(90):
     obs,*_=env.step(control(env,xyz,rot,-1.))
     if control_step>=49 and np.linalg.norm(obs['robot0_eef_pos']-xyz)<.004:break
   start_gap=float(np.linalg.norm(obs['robot0_eef_pos']-xyz)*1000)
   yellow_z=env.geometry()['positions']['yellow'][2]; lift=0.;touch=False; reached=False; max_touch_lift=0.;red_regrasp=False
   for step in range(500):
    if step%50==0:
     b={'observation.state':torch.from_numpy(state_vector(obs))[None],'task':[e['prompt']]}
     for i,cam in enumerate(('agentview','robot0_eye_in_hand'),1):
      im=env.sim.render(width=512,height=512,camera_name=cam)[::-1].copy()
      b[f'observation.images.camera{i}']=torch.from_numpy(im).permute(2,0,1)[None].float()/255
     torch.manual_seed(20261121+step//50);p.reset()
     with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
      noise=p.model.sample_noise((1,50,p.config.max_action_dim),'cuda');a=post(p.predict_action_chunk(pre(b),noise=noise))[0].float().cpu().numpy()
    obs,*_=env.step(np.clip(a[step%50],-1,1))
    geo=env.geometry(); dz=(geo['positions']['yellow'][2]-yellow_z)*1000
    contact=bool(env.check_contact(env.robots[0].gripper,env.blocks['yellow']))
    lift=max(lift,dz);touch|=contact
    if contact:max_touch_lift=max(max_touch_lift,dz)
    reached|=bool(geo[key][1]); red_regrasp |=bool(env.check_contact(env.robots[0].gripper,env.blocks['red']))
   row=dict(ep=ei,scripted_return=handoff,start_distance_mm=start_gap,yellow_contact=touch,yellow_max_lift_mm=lift,yellow_max_contact_lift_mm=max_touch_lift,yellow_goal=reached,red_recontact=red_regrasp,red_final_goal=geo[key][0]);results.append(row)
   print(row,flush=True);(out/'paired_home_handoff.json').write_text(json.dumps(results,indent=2))
  finally:env.close()
