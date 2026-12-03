"""Move only the initial red block, replay the same physical grasp, then hand off."""
from pathlib import Path
import json
import h5py
import numpy as np
import torch
from panda import base

out=Path(__file__).resolve().parent
def run(ep,offset_mm):
    e=base.entries[ep]
    cfg=base.RUN/f'train/rollout_150000/config_{ep:03}.json'
    with h5py.File(Path(base.META['raw_source'])/e['source_file']) as f:
        rec=json.loads(f.attrs['record'])
        frame=next(x['frame'] for x in rec['events'] if x['event']=='lift' and x['color']=='red')
        demo=f['action'][:frame]
        ref=f['state'][frame]
    env=base.make_env('slot',rec['seed'],512,True,cfg)
    try:
        env.set_episode_plan(rec['episode_plan'])
        obs=env.reset()
        for cam in base.CAMERAS:env._observables[cam+'_image'].set_enabled(False)
        block=env.blocks['red']
        joint=block.joints[0]
        q=env.sim.data.get_joint_qpos(joint).copy()
        q[0]+=offset_mm*.001
        env.sim.data.set_joint_qpos(joint,q)
        env.sim.forward()
        for a in demo:obs,*_=env.step(a)
        p=lambda:env.sim.data.body_xpos[env.body_ids['red']].copy()
        held=lambda:bool(env.check_contact(env.robots[0].gripper,block))
        if offset_mm==0:
            assert np.max(np.abs(base.state_vector(obs)-ref))<.001
        grip_offset=(env.robots[0].controller.ee_ori_mat.T@(p()-obs['robot0_eef_pos']))*1000
        row=dict(ep=ep,offset_mm=offset_mm,hand_xyz_mm=grip_offset.tolist(),
                 grasped=bool(held() and p()[2]>env.cfg['table_z']+env.half[2]+.009))
        if not row['grasped']:
            return row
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
            point=p()
            if held():stable.clear()
            else:stable.append(point)
            released=len(stable)>=10 and np.max(np.linalg.norm(np.array(stable[-10:])-point,axis=1))<=.002
            if released:break
        row.update(end_inward_mm=(point[:2]-slot)@unit*1000,end_slot_mm=np.linalg.norm(point[:2]-slot)*1000,
                   end_stack_mm=np.linalg.norm(point[:2]-env.center)*1000,strict_slot=bool(env.geometry()['slot_each'][0]),
                   released=bool(released),steps=step+1)
        return row
    finally:env.close()

if __name__=='__main__':
    for ep in base.ids[:5]:
        for offset in [0,6,-6]:
            dest=out/f'grasp_{ep}_{offset}.json'
            if not dest.exists():
                row=run(ep,offset);dest.write_text(json.dumps(row,indent=2));print(row,flush=True)
