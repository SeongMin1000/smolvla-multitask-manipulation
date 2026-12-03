"""Matched20s counterfactuals from logged30s states: replan10 vs execute50."""
import json,hashlib
from pathlib import Path
import h5py,numpy as np,torch,imageio.v2 as imageio
from lerobot.grad_project.simulation.five_block_goal_pair import make_env
from lerobot.grad_project.simulation.collect_custom_goal_pair import state_vector
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
ROOT=Path('/mnt/sda1/lerobot_experiments/panda_adaptive500_expertonly_150k_20261120');OUT=Path(__file__).resolve().parent/'paired';OUT.mkdir(exist_ok=False)
m=json.loads((ROOT/'split.json').read_text());torch.set_num_threads(2)
cp=ROOT/'train/checkpoints/125000/pretrained_model';policy=SmolVLAPolicy.from_pretrained(str(cp)).float().cuda().eval();pre,post=make_pre_post_processors(policy.config,pretrained_path=str(cp))
results=[];first_chunks={};initial_hashes={}
for folder,ei in [('rollout_train_125000',180),('rollout_train_125000',390),('rollout_125000',50)]:
 e=next(e for e in m['episodes'] if e['episode_index']==ei)
 with h5py.File(Path(m['raw_source'])/e['source_file']) as f:
  record=json.loads(f.attrs['record']);home=np.array(next(x['xyz'] for x in record['events'] if x['event']=='observe_pose'));expected_initial=f['state'][0]
 old=json.loads((ROOT/'train'/folder/f'trace_{ei:03d}.json').read_text());config=ROOT/'train'/folder/f'config_{ei:03d}.json'
 for horizon in (10,50):
  env=make_env(e['task'],record['seed'],512,True,config);writer=None
  try:
   env.set_episode_plan(record['episode_plan']);obs=env.reset();np.testing.assert_allclose(state_vector(obs),expected_initial,atol=1e-6,rtol=0)
   for cam in ('agentview','robot0_eye_in_hand'):env._observables[cam+'_image'].set_enabled(False)
   replay_error=0.
   for step in range(600):
    obs,*_=env.step(np.clip(np.array(old[step]['action'],dtype=np.float32),-1,1));geo=env.geometry()
    replay_error=max(replay_error,max(np.linalg.norm(np.asarray(geo['positions'][c])-old[step]['geometry']['positions'][c]) for c in env.order))
   assert replay_error<1e-5
   # Render current pre-action state. Use time-indexed noise common to both modes.
   def images():return [env.sim.render(width=512,height=512,camera_name=c)[::-1].copy() for c in ('agentview','robot0_eye_in_hand')]
   ims=images();digest=hashlib.sha256(state_vector(obs).tobytes()+b''.join(im.tobytes() for im in ims)).hexdigest()
   if horizon==10:initial_hashes[ei]=digest
   else:assert digest==initial_hashes[ei]
   yellow_z=env.geometry()['positions']['yellow'][2]
   writer=imageio.get_writer(OUT/f'{ei}_n{horizon}.mp4',fps=10,codec='libx264',quality=7)
   rows=[];chunks=[];last_ims=ims
   for local in range(400):
    if local%horizon==0:
     ims=images();batch={'observation.state':torch.from_numpy(state_vector(obs))[None],'task':[e['prompt']]}
     batch.update({f'observation.images.camera{i}':torch.from_numpy(im).permute(2,0,1)[None].float()/255 for i,im in enumerate(ims,1)})
     torch.manual_seed(m['seed']+ei)
     for _ in range((600+local)//10+1):noise=policy.model.sample_noise((1,50,policy.config.max_action_dim),'cuda')
     policy.reset()
     with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):actions=post(policy.predict_action_chunk(pre(batch),noise=noise))[0].float().cpu().numpy()
     chunks.append(dict(local_step=local,actions=actions.tolist()))
     if local==0:
      prefix_error=float(np.max(np.abs(actions[:10]-np.asarray([r['action'] for r in old[600:610]]))))
      if horizon==10:first_chunks[ei]=actions.copy()
      else:np.testing.assert_array_equal(actions,first_chunks[ei])
    obs,*_=env.step(np.clip(actions[local%horizon],-1,1));geo=env.geometry();dist=float(np.linalg.norm(obs['robot0_eef_pos']-home)*1000)
    rows.append(dict(local_step=local,home_distance_mm=dist,eef_xyz=obs['robot0_eef_pos'].tolist(),gripper=obs['robot0_gripper_qpos'].tolist(),red_contact=bool(env.check_contact(env.robots[0].gripper,env.blocks['red'])),yellow_height_change_mm=(geo['positions']['yellow'][2]-yellow_z)*1000,geometry=geo))
    if local%2==0:writer.append_data(np.concatenate(images(),axis=1))
   writer.close();writer=None
   summary=dict(episode=ei,task=e['task'],split=e['split'],execution_horizon=horizon,start_original_seconds=30,duration_seconds=20,initial_observation_sha256=digest,prefix_vs_historical_max_error=prefix_error,replay_error_m=replay_error,min_home_distance_mm=min(r['home_distance_mm'] for r in rows),end_home_distance_mm=rows[-1]['home_distance_mm'],first_within20mm_home_s=next((r['local_step']/20 for r in rows if r['home_distance_mm']<=20),None),max_yellow_lift_mm=max(r['yellow_height_change_mm'] for r in rows),final_geometry=rows[-1]['geometry'],video=f'{ei}_n{horizon}.mp4')
   (OUT/f'{ei}_n{horizon}_trace.json').write_text(json.dumps(rows));(OUT/f'{ei}_n{horizon}_chunks.json').write_text(json.dumps(chunks));results.append(summary);(OUT/'summary.json').write_text(json.dumps(results,indent=2));print(json.dumps(summary),flush=True)
  finally:
   if writer:writer.close()
   env.close()
(OUT/'complete.json').write_text(json.dumps(dict(completed=True,runs=len(results),full_task_success_evaluated=False,setting_changes='only number of actions executed before replanning; no weight/controller changes')))
