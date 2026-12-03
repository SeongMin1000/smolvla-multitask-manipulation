"""Paired Panda closed-loop 30s branches. The only intervention is a deadband on the native gripper command."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from lerobot.grad_project.simulation.collect_custom_goal_pair import state_vector
from lerobot.grad_project.simulation.five_block_goal_pair import make_env
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

OUT = Path(__file__).resolve().parent
ROOT = Path('/mnt/sda1/lerobot_experiments/panda_adaptive500_expertonly_150k_20261120')
META = json.loads((ROOT / 'split.json').read_text())
CAMERAS = ('agentview', 'robot0_eye_in_hand')
CHECKPOINT = ROOT / 'train/checkpoints/125000/pretrained_model'
torch.set_num_threads(2)


def predict(policy, pre, post, images, state, prompt, noise):
    batch = {'observation.state': torch.from_numpy(state)[None], 'task': [prompt]}
    for i, image in enumerate(images, 1):
        batch[f'observation.images.camera{i}'] = torch.from_numpy(image).permute(2, 0, 1)[None].float()/255
    policy.reset()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        return post(policy.predict_action_chunk(pre(batch), noise=noise))[0].float().cpu().numpy()


def main():
    policy = SmolVLAPolicy.from_pretrained(str(CHECKPOINT)).float().cuda().eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(CHECKPOINT))
    summaries = []
    for episode in (180, 390, 50):
        entry = next(e for e in META['episodes'] if e['episode_index'] == episode)
        folder = 'rollout_train_125000' if entry['split'] == 'train' else 'rollout_125000'
        directory = ROOT / 'train' / folder
        with h5py.File(Path(META['raw_source']) / entry['source_file']) as source:
            record = json.loads(source.attrs['record'])
        home = np.array(next(ev['xyz'] for ev in record['events'] if ev['event'] == 'observe_pose'))
        trace = json.loads((directory / f'trace_{episode:03d}.json').read_text())
        torch.manual_seed(META['seed'] + episode)
        noises = [policy.model.sample_noise((1, 50, policy.config.max_action_dim), 'cuda') for _ in range(116)]
        for mode in ("proportional",):
            env = make_env(entry['task'], record['seed'], 512, True, directory / f'config_{episode:03d}.json')
            try:
                env.set_episode_plan(record['episode_plan'])
                obs = env.reset()
                for cam in CAMERAS:
                    env._observables[cam+'_image'].set_enabled(False)
                for row in trace[:600]:
                    obs, *_ = env.step(np.clip(np.asarray(row['action'], dtype=np.float32), -1, 1))
                # Same logged 30-second prefix; change execution only from the branch point.
                jaw = env.robots[0].gripper
                def proportional(action):
                    jaw.current_action = np.clip(jaw.current_action + np.array([-1., 1.])*jaw.speed*np.clip(action,-1.,1.), -1., 1.)
                    return jaw.current_action
                jaw.format_action = proportional
                geometry = env.geometry()
                for color in env.order:
                    np.testing.assert_allclose(geometry['positions'][color], trace[599]['geometry']['positions'][color], atol=1e-6, rtol=0)
                initial_z = geometry['positions']['yellow'][2]
                rows, chunks = [], []
                for step in range(600):
                    if step % 50 == 0:
                        images = [env.sim.render(width=512, height=512, camera_name=cam)[::-1].copy() for cam in CAMERAS]
                        state = state_vector(obs)
                        actions = predict(policy, pre, post, images, state, entry['prompt'], noises[60+step//10])
                        if step == 0:
                            digest = hashlib.sha256(state.tobytes()+b''.join(im.tobytes() for im in images)).hexdigest()
                            previous = OUT.parent / 'gripper_deadband_125k'
                            reference = json.loads((previous / f'{episode}_0.0.json').read_text())
                            expected = next(x for x in json.loads((previous/'summary.json').read_text()) if x['episode']==episode and x['threshold']==0)
                            assert digest == expected['initial_hash']
                            np.testing.assert_array_equal(actions, np.array(reference['chunks'][0],np.float32))
                        chunks.append(actions.tolist())
                    action = np.clip(actions[step % 50], -1, 1)
                    raw = float(action[-1])
                    obs, *_ = env.step(action)
                    geometry = env.geometry()
                    goals = geometry[entry['task']+'_each']
                    height = (geometry['positions']['yellow'][2]-initial_z)*1000
                    rows.append(dict(step=step+1, raw_gripper=raw, applied_gripper=float(action[-1]),
                                     finger_span_mm=float(np.abs(obs['robot0_gripper_qpos']).sum()*1000),
                                     home_mm=float(np.linalg.norm(obs['robot0_eef_pos']-home)*1000),
                                     yellow_lift_mm=height, yellow_contact=bool(env.check_contact(env.robots[0].gripper,env.blocks['yellow'])),
                                     red_goal=goals[0], yellow_goal=goals[1]))
                stats = dict(episode=episode, task=entry['task'], mode=mode, initial_hash=digest,
                             first_chunk_small=sum(0 < abs(row['raw_gripper']) < .1 for row in rows[:50]),
                             span_at_replan_mm=rows[49]['finger_span_mm'], next_raw_gripper_mean=float(np.mean(np.array(chunks[1])[:,-1])),
                             next_z_command_mean=float(np.mean(np.array(chunks[1])[:,2])),
                             min_home_mm=min(row['home_mm'] for row in rows),
                             yellow_lift_with_red_mm=max([0.]+[row['yellow_lift_mm'] for row in rows if row['yellow_contact'] and row['red_goal']]),
                             yellow_contact=any(row['yellow_contact'] for row in rows),
                             yellow_placed=any(row['yellow_goal'] and row['red_goal'] for row in rows),
                             red_final=rows[-1]['red_goal'])
                summaries.append(stats)
                (OUT / f'{episode}_{mode}.json').write_text(json.dumps(dict(trace=rows, chunks=chunks)))
                (OUT / 'summary.json').write_text(json.dumps(summaries, indent=2))
                print(stats, flush=True)
            finally:
                env.close()


if __name__ == '__main__':
    main()
