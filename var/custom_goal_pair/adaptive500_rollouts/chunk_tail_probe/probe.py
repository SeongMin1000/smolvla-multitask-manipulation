"""Reconstruct logged input/noise and inspect unexecuted50-action tails. No policy edits."""
import json
from pathlib import Path
import h5py,numpy as np,torch
from PIL import Image
from lerobot.grad_project.simulation.five_block_goal_pair import make_env
from lerobot.grad_project.simulation.collect_custom_goal_pair import state_vector
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
ROOT=Path('/mnt/sda1/lerobot_experiments/panda_adaptive500_expertonly_150k_20261120')
OUT=Path(__file__).resolve().parent
m=json.loads((ROOT/'split.json').read_text())
torch.set_num_threads(2)
ckpt=ROOT/'train/checkpoints/125000/pretrained_model'
policy=SmolVLAPolicy.from_pretrained(str(ckpt)).float().cuda().eval()
pre,post=make_pre_post_processors(policy.config,pretrained_path=str(ckpt))
assert policy.config.n_action_steps==10 and policy.config.chunk_size==50
anchors=[400,600,610,620,630,640,1200,3000]
reports=[]
for folder,ei in [('rollout_train_125000',180),('rollout_train_125000',390),('rollout_125000',50)]:
 e=next(e for e in m['episodes'] if e['episode_index']==ei)
 with h5py.File(Path(m['raw_source'])/e['source_file']) as f:
  record=json.loads(f.attrs['record']);expected_initial=state_vector_dummy=f['state'][0]
  expected_images=[f['obs/'+c+'_image'][0] for c in ['agentview','robot0_eye_in_hand']]
  home=np.array(next(x['xyz'] for x in record['events'] if x['event']=='observe_pose'))
 trace=json.loads((ROOT/'train'/folder/f'trace_{ei:03d}.json').read_text())
 env=make_env(e['task'],record['seed'],512,True,ROOT/'train'/folder/f'config_{ei:03d}.json')
 try:
  env.set_episode_plan(record['episode_plan']);obs=env.reset()
  np.testing.assert_allclose(state_vector(obs),expected_initial,atol=1e-6,rtol=0)
  for camera,im in zip(['agentview','robot0_eye_in_hand'],expected_images):
   np.testing.assert_array_equal(obs[camera+'_image'][::-1],im)
   direct=env.sim.render(width=512,height=512,camera_name=camera)[::-1].copy()
   np.testing.assert_array_equal(direct,im)
   env._observables[camera+'_image'].set_enabled(False)
  max_replay_error=0.
  for step in range(max(anchors)+1):
   if step in anchors:
    images=[env.sim.render(width=512,height=512,camera_name=c)[::-1].copy() for c in ['agentview','robot0_eye_in_hand']]
    batch={'observation.state':torch.from_numpy(state_vector(obs))[None],'task':[e['prompt']]}
    batch.update({f'observation.images.camera{i}':torch.from_numpy(im).permute(2,0,1)[None].float()/255 for i,im in enumerate(images,1)})
    # Normal inference consumes precisely one50xmax_action_dim noise tensor per10steps.
    torch.manual_seed(m['seed']+ei)
    for _ in range(step//10+1):noise=policy.model.sample_noise((1,50,policy.config.max_action_dim),'cuda')
    policy.reset()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
     actions=post(policy.predict_action_chunk(pre(batch),noise=noise))[0].float().cpu().numpy()
    logged=np.asarray([r['action'] for r in trace[step:step+10]],dtype=np.float32)
    max_error=float(np.abs(actions[:10]-logged).max())
    assert max_error<1e-4,('historical chunk reconstruction mismatch',ei,step,max_error)
    current=obs['robot0_eef_pos'];direction=home-current;direction/=np.linalg.norm(direction)
    blocks=[]
    for b in range(5):
     a=np.clip(actions[b*10:(b+1)*10],-1,1)
     delta=a[:,:3].sum(0)*.05
     blocks.append(dict(actions=f'{b*10+1}-{(b+1)*10}',nominal_xyz_sum_mm=(delta*1000).tolist(),nominal_home_projection_mm=float(delta@direction*1000),mean_gripper=float(a[:,-1].mean()),close_fraction=float((a[:,-1]>0).mean())))
    rep=dict(episode=ei,folder=folder,task=e['task'],step=step,seconds=step/20,historical_first10_max_abs_error=max_error,replay_max_block_position_error_m=max_replay_error,eef_xyz=current.tolist(),home_xyz=home.tolist(),home_distance_mm=float(np.linalg.norm(home-current)*1000),segments=blocks,actions=actions.tolist())
    reports.append(rep)
    (OUT/'results.json').write_text(json.dumps(dict(scope='Historical50-action chunks, exact first10 agreement; nominal sums are commands, not executed EEF displacement',reports=reports),indent=2))
    Image.fromarray(np.concatenate(images,axis=1)).save(OUT/f'{ei}_{step}.jpg')
    print(json.dumps({k:v for k,v in rep.items() if k!='actions'}),flush=True)
   a=np.asarray(trace[step]['action'],dtype=np.float32);obs,*_=env.step(np.clip(a,-1,1));geo=env.geometry()
   max_replay_error=max(max_replay_error,max(np.linalg.norm(np.asarray(geo['positions'][c])-trace[step]['geometry']['positions'][c]) for c in env.order))
   assert max_replay_error<1e-5,('replay mismatch',ei,step,max_replay_error)
 finally:env.close()
(OUT/'complete.json').write_text(json.dumps(dict(completed=True,episodes=3,anchors_per_episode=len(anchors),reports=len(reports))))
