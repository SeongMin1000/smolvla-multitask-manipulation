"""Held-out layout closed-loop validation; geometry is used only for scoring."""
import json
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
import torch


def evaluate(policy, pre, post, manifest, output, max_steps=3600, limit=None,
             split='validation', episode_ids=None):
    from lerobot.grad_project.simulation.collect_custom_goal_pair import state_vector
    from lerobot.grad_project.simulation.five_block_goal_pair import make_env
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if split not in ('train', 'validation'):
        raise ValueError(f'Unsupported evaluation split: {split}')
    if episode_ids is None:
        if split != 'validation':
            raise ValueError('Training-layout evaluation requires explicit episode IDs')
        episode_ids = manifest['validation_rollout_episode_ids']
    ids = episode_ids[:limit]
    assert len(ids) == len(set(ids))
    entries = {e['episode_index']: e for e in manifest['episodes']}
    assert all(entries[ei]['split'] == split for ei in ids)
    results = []
    policy.eval()
    cameras = ('agentview', 'robot0_eye_in_hand')
    for ei in ids:
        entry = next(e for e in manifest['episodes'] if e['episode_index'] == ei)
        assert entry['split'] == split
        with h5py.File(Path(manifest['raw_source']) / entry['source_file']) as f:
            record = json.loads(f.attrs['record'])
            config = json.loads(f.attrs['config'])
            expected_state = f['state'][0]
            expected_images = [f[f'obs/{c}_image'][0] for c in cameras]
        cfg = output / f'config_{ei:03d}.json'
        cfg.write_text(json.dumps(config))
        env = make_env(entry['task'], record['seed'], 512, True, cfg)
        writer = None
        try:
            env.set_episode_plan(record['episode_plan'])
            obs = env.reset()
            np.testing.assert_allclose(state_vector(obs), expected_state, atol=1e-6, rtol=0)
            for c, expected in zip(cameras, expected_images, strict=True):
                np.testing.assert_array_equal(obs[c+'_image'][::-1], expected)
            policy.reset()
            torch.manual_seed(manifest['seed'] + ei)
            video = f'{entry["task"]}_{ei:03d}.mp4'
            writer = imageio.get_writer(output / video, fps=10, codec='libx264', quality=6)
            stable_positions, placed_order, seen = [], [], set()
            clipped = 0
            success = False
            trace = []
            for step in range(max_steps):
                batch = {'observation.state': torch.from_numpy(state_vector(obs))[None], 'task': [entry['prompt']]}
                for i, c in enumerate(cameras, 1):
                    batch[f'observation.images.camera{i}'] = torch.from_numpy(obs[c+'_image'][::-1].copy()).permute(2,0,1)[None].float()/255
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    action = post(policy.select_action(pre(batch)))[0].float().cpu().numpy()
                assert action.shape == (7,) and np.isfinite(action).all()
                clipped += int((np.abs(action) > 1).sum())
                obs, _, _, _ = env.step(np.clip(action, -1, 1))
                geo = env.geometry()
                for color, at_goal in zip(env.order, geo[entry['task']+'_each'], strict=True):
                    if at_goal and color not in seen:
                        placed_order.append(color); seen.add(color)
                xyz = np.array([geo['positions'][c] for c in env.order])
                retreat = float(np.linalg.norm(xyz - obs['robot0_eef_pos'], axis=1).min())
                if geo[entry['task']]:
                    stable_positions.append(xyz)
                    stable_positions = stable_positions[-100:]
                else:
                    stable_positions = []
                if len(stable_positions) == 100:
                    motion = float(np.linalg.norm(np.array(stable_positions)-stable_positions[0], axis=2).max())
                    success = motion <= .002 and retreat >= .10 and placed_order == env.order
                if step % 2 == 0:
                    writer.append_data(np.concatenate([obs[c+'_image'][::-1] for c in cameras], axis=1))
                trace.append({'step': step, 'action': action.tolist(), 'geometry': geo, 'retreat_m': retreat})
                if success:
                    break
            result = {'episode': ei, 'task': entry['task'], 'success': success, 'steps': step+1,
                      'placed_order': placed_order, 'final_geometry': geo, 'clipped_components': clipped, 'video': video}
            results.append(result)
            (output / f'trace_{ei:03d}.json').write_text(json.dumps(trace))
            (output / 'episodes.json').write_text(json.dumps(results, indent=2))
            print(json.dumps({'rollout': result}), flush=True)
        finally:
            if writer is not None:
                writer.close()
            env.close()
    summary = {'episodes': results, 'max_steps': max_steps, 'chunk': 50, 'replan': 10,
               'criterion': 'all five correct goals continuously 5s, <=2mm motion, >=10cm final retreat, first goal arrivals in prescribed color order',
               'scope': f'{split} layouts; not independent final test',
               'split': split,
               'rates': {t: sum(r['success'] for r in results if r['task']==t)/max(1,sum(r['task']==t for r in results)) for t in ('slot','stack')}}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    return summary
