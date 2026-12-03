"""Paired transport-height intervention; same history, XY path, goal and task."""
from pathlib import Path
import json
import h5py
import numpy as np
import torch
import panda as pilot
from panda import base,control

out=Path(__file__).resolve().parent
def run(ep,lower_mm):
    e=base.entries[ep]
    cfg=base.RUN/f'train/rollout_150000/config_{ep:03}.json'
    with h5py.File(Path(base.META['raw_source'])/e['source_file']) as f:
        rec=json.loads(f.attrs['record'])
        transport=np.flatnonzero((f['phase'][:]==b'transport')&(f['color'][:]==b'red'))
        i=int(transport[len(transport)//2])
        demo=f['action'][:i]
        ref=f['physics'][i]
        state=f['state'][i]
    env=base.make_env('slot',rec['seed'],512,True,cfg)
    try:
        env.set_episode_plan(rec['episode_plan'])
        obs=env.reset()
        for cam in base.CAMERAS:env._observables[cam+'_image'].set_enabled(False)
        for a in demo:obs,*_=env.step(a)
        if np.max(np.abs(env.sim.get_state().flatten()-ref))>1e-7:
            env.sim.set_state_from_flattened(ref);env.sim.forward()
            obs=env._get_observations(force_update=True)
        assert np.max(np.abs(base.state_vector(obs)-state))<.001
        xyz=obs['robot0_eef_pos'].copy()
        rot=env.robots[0].controller.ee_ori_mat.copy()
        block=lambda:env.sim.data.body_xpos[env.body_ids['red']].copy()
        held=lambda:bool(env.check_contact(env.robots[0].gripper,env.blocks['red']))
        before=block()
        assert held()
        for t in range(25):
            target=xyz+np.array([0,0,-lower_mm*.001*min((t+1)/15,1)])
            obs,*_=env.step(control(env,target,rot,1.))
        change=(block()-before)*1000
        assert abs(change[2]+lower_mm)<3 and np.linalg.norm(change[:2])<3 and held(),(ep,change)
        slot=np.array(env.slot_by_color['red'])
        unit=(env.center-slot)/np.linalg.norm(env.center-slot)
        torch.manual_seed(base.META['seed']+ep*10)
        stable=[]
        for step in range(360):
            if step%10==0:
                frames=[env.sim.render(width=512,height=512,camera_name=c)[::-1].copy() for c in base.CAMERAS]
                noise=base.model.model.sample_noise((1,50,base.model.config.max_action_dim),'cuda')
                a=base.predict(base.model,base.pre,base.post,frames,base.state_vector(obs),e['prompt'],noise)
            obs,*_=env.step(np.clip(a[step%10],-1,1))
            p=block()
            if held():stable.clear()
            else:stable.append(p)
            released=len(stable)>=10 and np.max(np.linalg.norm(np.array(stable[-10:])-p,axis=1))<=.002
            if released:break
        return dict(ep=ep,lower_mm=lower_mm,delta_xyz_mm=change.tolist(),end_inward_mm=(p[:2]-slot)@unit*1000,
                    end_slot_mm=np.linalg.norm(p[:2]-slot)*1000,end_stack_mm=np.linalg.norm(p[:2]-env.center)*1000,
                    strict_slot=bool(env.geometry()['slot_each'][0]),released=bool(released),steps=step+1)
    finally:env.close()
if __name__=='__main__':
    for ep in base.ids[:5]:
        for level in [0,25]:
            output=out/f'height_{ep}_{level}.json'
            if not output.exists():
                row=run(ep,level);output.write_text(json.dumps(row,indent=2));print(row,flush=True)
