"""Paired closed-loop yellow pickup after a recorded validation rollout placed red."""
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from lerobot.grad_project.simulation.collect_custom_goal_pair import control, state_vector
from lerobot.grad_project.simulation.five_block_goal_pair import make_env
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

OUT = Path(__file__).resolve().parent
RUN = Path('/mnt/sda1/lerobot_experiments/panda_adaptive500_expertonly_150k_20261120')
ROLLOUT = RUN / 'train/rollout_150000'
CKPT = RUN / 'train/checkpoints/150000/pretrained_model'
CAMERAS = ('agentview', 'robot0_eye_in_hand')
WINDOW = 600


def read_json(path):
    return json.loads(path.read_text())


def images(env):
    return [env.sim.render(width=512, height=512, camera_name=name)[::-1].copy() for name in CAMERAS]


def evaluate_arm(policy, pre, post, entry, record, home, trace, fork, assist, seed):
    ep = entry['episode_index']
    key = entry['task'] + '_each'
    env = make_env(entry['task'], record['seed'], 512, True, ROLLOUT / f'config_{ep:03}.json')
    try:
        env.set_episode_plan(record['episode_plan'])
        obs = env.reset()
        for cam in CAMERAS:
            env._observables[cam + '_image'].set_enabled(False)
        for row in trace[:fork]:
            obs, *_ = env.step(np.clip(np.asarray(row['action'], dtype=np.float32), -1, 1))
        geo = env.geometry()
        assert geo[key][0] and not geo[key][1]
        for name, actual in geo['positions'].items():
            np.testing.assert_allclose(actual, trace[fork-1]['geometry']['positions'][name], atol=1e-6, rtol=0)
        fork_hash = hashlib.sha256(b''.join(x.tobytes() for x in [
            env.sim.get_state().flatten(), state_vector(obs), env.robots[0].gripper.current_action, *images(env)
        ])).hexdigest()
        xyz, rotation = np.asarray(home['xyz']), np.asarray(home['rotation'])
        yellow_z = geo['positions']['yellow'][2]
        assist_steps = 0
        if assist:
            for i in range(90):
                obs, *_ = env.step(control(env, xyz, rotation, -1.))
                assist_steps = i + 1
                if assist_steps >= 50 and np.linalg.norm(obs['robot0_eef_pos'] - xyz) < .004:
                    break
        home_mm = float(np.linalg.norm(obs['robot0_eef_pos'] - xyz) * 1000)
        start_red = bool(env.geometry()[key][0])
        policy.reset()
        torch.manual_seed(seed)
        rows = []
        for step in range(WINDOW):
            if step % 10 == 0:
                batch = {'observation.state': torch.from_numpy(state_vector(obs))[None], 'task': [entry['prompt']]}
                for camera, frame in enumerate(images(env), 1):
                    batch[f'observation.images.camera{camera}'] = torch.from_numpy(frame).permute(2,0,1)[None].float()/255
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    chunk = post(policy.predict_action_chunk(pre(batch)))[0].float().cpu().numpy()
                assert chunk.shape == (50,7) and np.isfinite(chunk).all()
            obs, *_ = env.step(np.clip(chunk[step % 10], -1, 1))
            geo = env.geometry()
            pos = np.asarray(geo['positions']['yellow'])
            contact = bool(env.check_contact(env.robots[0].gripper, env.blocks['yellow']))
            rows.append(dict(step=step+1, yellow_contact=contact, yellow_height_mm=float((pos[2]-yellow_z)*1000),
                             yellow_xy_gap_mm=float(np.linalg.norm(obs['robot0_eef_pos'][:2]-pos[:2])*1000),
                             red_goal=bool(geo[key][0]), yellow_goal=bool(geo[key][1])))
        label = 'assisted' if assist else 'unassisted'
        with (OUT / f'{ep:03}_{label}.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
        lift=max([0.] + [r['yellow_height_mm'] for r in rows if r['yellow_contact']])
        return dict(episode=ep, task=entry['task'], condition=label, fork_actions=fork, seed=seed,
                    fork_hash=fork_hash, assist_steps=assist_steps, home_gap_mm=home_mm,
                    red_goal_at_policy_start=start_red, yellow_contact=any(r['yellow_contact'] for r in rows),
                    max_contact_lift_mm=lift, lifted_20mm=lift>=20.,
                    yellow_goal_ever=any(r['yellow_goal'] for r in rows),
                    final_both_goals_half_second=all(r['yellow_goal'] and r['red_goal'] for r in rows[-10:]),
                    red_final=rows[-1]['red_goal'], min_yellow_xy_gap_mm=min(r['yellow_xy_gap_mm'] for r in rows))
    finally:
        env.close()


def main():
    torch.set_num_threads(2)
    meta=read_json(RUN/'split.json')
    policy=SmolVLAPolicy.from_pretrained(str(CKPT)).float().cuda().eval()
    assert policy.config.chunk_size == 50 and policy.config.n_action_steps == 10
    pre,post=make_pre_post_processors(policy.config,pretrained_path=str(CKPT))
    entries={e['episode_index']:e for e in meta['episodes']}
    selected=[r['episode'] for r in read_json(ROLLOUT/'summary.json')['episodes'] if 'red' in r['placed_order']]
    assert len(selected)==7
    results=[]
    for ep in selected:
        entry=entries[ep]
        assert entry['split']=='validation'
        trace=read_json(ROLLOUT/f'trace_{ep:03}.json')
        key=entry['task']+'_each'
        fork=next(n for n in range(10,len(trace),10) if all(r['geometry'][key][0] for r in trace[n-10:n]))
        with h5py.File(Path(meta['raw_source'])/entry['source_file']) as f:
            record=json.loads(f.attrs['record'])
        home=next(e for e in record['events'] if e['event']=='observe_pose')
        for assist in (False,True):
            row=evaluate_arm(policy,pre,post,entry,record,home,trace,fork,assist,meta['seed']+ep)
            if assist:
                assert row['fork_hash']==results[-1]['fork_hash']
            results.append(row)
            print(json.dumps(row),flush=True)
    (OUT/'results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
