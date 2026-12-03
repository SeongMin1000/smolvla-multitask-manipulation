"""Closed-loop paired prompt forks after replaying a recorded successful grasp."""
from pathlib import Path
import json,sys,hashlib
import h5py,numpy as np,torch
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT/'var/custom_goal_pair/adaptive500_rollouts/gripper_deadband_125k'))
from probe import CAMERAS,ROOT as RUN,META,predict,make_env,state_vector,SmolVLAPolicy,make_pre_post_processors
OUT=Path(__file__).resolve().parent
ck=RUN/'train/checkpoints/150000/pretrained_model'
model=SmolVLAPolicy.from_pretrained(str(ck)).float().cuda().eval()
pre,post=make_pre_post_processors(model.config,pretrained_path=str(ck))
prompts={e['task']:e['prompt'] for e in META['episodes']}
assert len(set(e['prompt'] for e in META['episodes']))==2
entries={e['episode_index']:e for e in META['episodes']}
ids=META['validation_rollout_episode_ids']
def digest(xs):return hashlib.sha256(b''.join(x.tobytes() for x in xs)).hexdigest()
def run(ep,color):
 e=entries[ep];assert e['split']=='validation'
 dest=OUT/f'{ep:03}_{color}.json'
 if dest.exists():return
 cfg=RUN/f'train/rollout_150000/config_{ep:03}.json'
 with h5py.File(Path(META['raw_source'])/e['source_file']) as f:
  rec=json.loads(f.attrs['record'])
  anchor=next(x['frame'] for x in rec['events'] if x['event']=='lift' and x['color']==color)
  assert f['phase'][anchor]==b'transport' and f['color'][anchor].decode()==color
  demo=f['action'][:anchor];refstate=f['state'][anchor];refphys=f['physics'][anchor]
  refimages=[f['obs/'+c+'_image'][anchor] for c in CAMERAS]
 out=[];pairhash=None
 for task in ['slot','stack']:
  env=make_env(e['task'],rec['seed'],512,True,cfg)
  try:
   env.set_episode_plan(rec['episode_plan']);obs=env.reset()
   for cam in CAMERAS:env._observables[cam+'_image'].set_enabled(False)
   for act in demo:obs,*_=env.step(act)
   phys=env.sim.get_state().flatten()
   imgs=lambda:[env.sim.render(width=512,height=512,camera_name=c)[::-1].copy() for c in CAMERAS]
   frames=imgs();err=float(np.max(np.abs(phys-refphys)))
   # HDF5 stored actions can be float32, so contact simulation may diverge.
   # Restore the recorded time/qpos/qvel if necessary, retaining the replayed motor/controller state.
   if err>1e-7:
    env.sim.set_state_from_flattened(refphys);env.sim.forward()
    obs=env._get_observations(force_update=True);frames=imgs()
   s=state_vector(obs);se=float(np.max(np.abs(s-refstate)))
   mae=[float(np.abs(a.astype(float)-b).mean()) for a,b in zip(frames,refimages)]
   assert se<.001 and max(mae)<1,(ep,color,se,mae)
   k=env.order.index(color);geo=env.geometry()
   assert env.check_contact(env.robots[0].gripper,env.blocks[color])
   start=np.array(geo['positions'][color]);assert start[2]>env.cfg['table_z']+env.half[2]+.009
   pos=lambda:np.array(env.sim.data.body_xpos[env.body_ids[color]])
   h=digest([env.sim.get_state().flatten(),s,*frames,env.robots[0].gripper.current_action.copy()])
   if pairhash:assert h==pairhash
   pairhash=h
   torch.manual_seed(META['seed']+ep*10+k)
   targets=np.array([env.slot_by_color[color],env.center])
   trail=[];stable=[];outcome='timeout';goal_ok=[False,False]
   for step in range(360):
    if step%10==0:
     noise=model.model.sample_noise((1,50,model.config.max_action_dim),'cuda')
     a=predict(model,pre,post,frames if step==0 else imgs(),state_vector(obs),prompts[task],noise)
    obs,*_=env.step(np.clip(a[step%10],-1,1))
    p=pos();held=bool(env.check_contact(env.robots[0].gripper,env.blocks[color]))
    g=env.geometry()
    trail.append([step,*p.tolist(),int(held),int(g['slot_each'][k]),int(g['stack_each'][k])])
    if held: stable=[]
    else:stable.append(p)
    if len(stable)>=10 and np.max(np.linalg.norm(np.array(stable[-10:])-p,axis=1))<=.002:
     ds=np.linalg.norm(targets-p[:2],axis=1)
     outcome=['slot','stack'][ds.argmin()] if ds.min()<=.020 else 'elsewhere'
     goal_ok=[bool(g[t+'_each'][k]) for t in ['slot','stack']]
     break
   ds=np.linalg.norm(targets-p[:2],axis=1)
   out.append(dict(ep=ep,color=color,history=e['task'],prompt=task,frame=anchor,steps=step+1,start_hash=h,
    replay_max_diff=err,start_state_error=se,image_mae=mae,xy_outcome=outcome,native_geometry=goal_ok,
    start_xyz=start.tolist(),targets=targets.tolist(),slot_mm=float(ds[0]*1000),stack_mm=float(ds[1]*1000),trail=trail))
  finally:env.close()
 dest.write_text(json.dumps(out))
 print('PAIR',ep,color,[(b['prompt'],b['xy_outcome'],b['steps']) for b in out],flush=True)
if __name__=='__main__':
 for ep in [ep for pair in zip(ids[:5],ids[5:]) for ep in pair]:
  for c in ['red','wood','green']:run(ep,c)
