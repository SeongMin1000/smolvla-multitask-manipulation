"""Paired red-slot closed-loop test at the onset of descent."""
import json
import sys
from pathlib import Path
import h5py
import numpy as np
import torch

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent / 'panda150k_postgrasp_prompt_20261122'))
import run as base
from lerobot.grad_project.simulation.collect_custom_goal_pair import control

def trial(ep, shift):
    entry = base.entries[ep]
    assert entry['task'] == 'slot' and entry['split'] == 'validation'
    with h5py.File(Path(base.META['raw_source']) / entry['source_file']) as f:
        record = json.loads(f.attrs['record'])
        anchor = int(np.flatnonzero((f['phase'][:] == b'descend_place') & (f['color'][:] == b'red'))[0])
        demo = f['action'][:anchor]
        reference = f['physics'][anchor]
        refstate = f['state'][anchor]
    cfg = base.RUN / f'train/rollout_150000/config_{ep:03d}.json'
    env = base.make_env('slot', record['seed'], 512, True, cfg)
    try:
        env.set_episode_plan(record['episode_plan'])
        obs = env.reset()
        for cam in base.CAMERAS:
            env._observables[cam+'_image'].set_enabled(False)
        for a in demo:
            obs, *_ = env.step(a)
        if np.max(np.abs(env.sim.get_state().flatten()-reference)) > 1e-7:
            env.sim.set_state_from_flattened(reference)
            env.sim.forward()
            obs = env._get_observations(force_update=True)
        assert np.max(np.abs(base.state_vector(obs)-refstate)) < .001
        slot = np.array(env.slot_by_color['red'])
        direction = np.array(env.center)-slot
        direction /= np.linalg.norm(direction)
        block = lambda: env.sim.data.body_xpos[env.body_ids['red']].copy()
        held = lambda: bool(env.check_contact(env.robots[0].gripper, env.blocks['red']))
        start = block()
        xyz = obs['robot0_eef_pos'].copy()
        ori = env.robots[0].controller.ee_ori_mat.copy()
        assert held()
        for t in range(25):
            target = xyz + np.r_[direction*shift*.001*min((t+1)/15,1), 0.]
            obs, *_ = env.step(control(env,target,ori,1.))
        handoff = block()
        assert held() and abs(handoff[2]-start[2]) < .004, (ep,shift,handoff-start)
        initial_offset = (handoff[:2]-start[:2]) @ direction * 1000
        assert abs(initial_offset - shift) < 3, (ep,shift,initial_offset)
        torch.manual_seed(base.META['seed']+ep*10)
        stable = []
        for step in range(240):
            if step % 10 == 0:
                frames = [env.sim.render(width=512,height=512,camera_name=c)[::-1].copy() for c in base.CAMERAS]
                noise = base.model.model.sample_noise((1,50,base.model.config.max_action_dim),'cuda')
                a = base.predict(base.model,base.pre,base.post,frames,base.state_vector(obs),entry['prompt'],noise)
            obs,*_ = env.step(np.clip(a[step%10],-1,1))
            p = block()
            if held():
                stable.clear()
            else:
                stable.append(p)
            released = len(stable)>=10 and np.max(np.linalg.norm(np.array(stable[-10:])-p,axis=1))<=.002
            if released:
                break
        return dict(ep=ep,shift_mm=shift,actual_shift_mm=initial_offset,
                    start_signed_mm=float((handoff[:2]-slot)@direction*1000),
                    end_signed_mm=float((p[:2]-slot)@direction*1000),
                    end_slot_mm=float(np.linalg.norm(p[:2]-slot)*1000),
                    end_center_mm=float(np.linalg.norm(p[:2]-env.center)*1000),
                    steps=step+1,released=bool(released),slot_ok=bool(env.geometry()['slot_each'][0]),
                    handoff_dz_mm=float((handoff[2]-start[2])*1000))
    finally:
        env.close()

if __name__ == '__main__':
    for ep in base.ids[:5]:
        for shift in [0,15,-15]:
            dest=out/f'panda_{ep}_{shift}.json'
            if not dest.exists():
                row=trial(ep,shift)
                dest.write_text(json.dumps(row,indent=2))
                print(row,flush=True)
