"""Matched full rollouts from the recorded initial layouts, with 50 actions per inference."""
import hashlib
import json
import sys
from collections import deque
from pathlib import Path

import h5py
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / 'gripper_deadband_125k'))
from probe import CAMERAS, CHECKPOINT, META, ROOT, predict
from lerobot.grad_project.simulation.collect_custom_goal_pair import state_vector
from lerobot.grad_project.simulation.five_block_goal_pair import make_env
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def simulate(policy, pre, post, entry, record, images0, state0, cfg, noises, threshold):
    episode = entry['episode_index']
    env = make_env(entry['task'], record['seed'], 512, True, cfg)
    try:
        env.set_episode_plan(record['episode_plan'])
        obs = env.reset()
        np.testing.assert_allclose(state_vector(obs), state0, atol=1e-6, rtol=0)
        for cam, expected in zip(CAMERAS, images0, strict=True):
            np.testing.assert_array_equal(obs[cam+'_image'][::-1], expected)
            env._observables[cam+'_image'].set_enabled(False)
        colors = list(env.order)
        initial_height = np.array([env.geometry()['positions'][c][2] for c in colors])
        stable = deque(maxlen=100)
        placed_order = []
        rows, actions = [], []
        success = False
        for i in range(3600):
            if i % 50 == 0:
                imgs = [env.sim.render(width=512,height=512,camera_name=c)[::-1].copy() for c in CAMERAS]
                if i == 0:
                    for im, expected in zip(imgs, images0, strict=True):
                        np.testing.assert_array_equal(im, expected)
                chunk = predict(policy, pre, post, imgs, state_vector(obs), entry['prompt'], noises[i//50])
                if i == 0:
                    chunk_hash = hashlib.sha256(chunk.tobytes()).hexdigest()
            action = np.clip(chunk[i%50], -1, 1)
            if abs(action[-1]) < threshold:
                action[-1] = 0
            obs, *_ = env.step(action)
            g = env.geometry()
            xyz = np.array([g['positions'][c] for c in colors])
            goals = np.asarray(g[entry['task']+'_each'], dtype=bool)
            contacts = np.array([env.check_contact(env.robots[0].gripper, env.blocks[c]) for c in colors])
            lifts = contacts & (xyz[:,2]-initial_height >= .020)
            rows.append((lifts, goals))
            actions.append(action.copy())
            for c, at_goal in zip(colors, goals):
                if at_goal and c not in placed_order:
                    placed_order.append(c)
            if goals.all():
                stable.append(xyz)
            else:
                stable.clear()
            if len(stable) == 100:
                success = bool(np.linalg.norm(np.array(stable)-stable[0],axis=2).max() <= .002
                               and np.linalg.norm(xyz-obs['robot0_eef_pos'],axis=1).min() >= .10
                               and placed_order == colors)
            if success:
                break
        lifts, goals = np.asarray(rows).transpose(1,0,2)
        # Count progress only after the previous ordered placement, with previous goals intact.
        start = 0
        lifted, placed = [], []
        for j in range(5):
            held_previous = goals[:, :j].all(axis=1)
            candidates = np.flatnonzero(lifts[start:, j] & held_previous[start:])
            t = int(start+candidates[0]) if candidates.size else None
            lifted.append(t)
            candidates = np.flatnonzero((goals[:,j] & held_previous)[t+1:]) if t is not None else []
            t = int(t+1+candidates[0]) if len(candidates) else None
            placed.append(t)
            start = len(goals) if t is None else t+1
        stem = f'{episode}_{threshold:.1f}'
        np.savez_compressed(OUT/(stem+'.npz'), lifts=lifts, goals=goals, actions=actions)
        result = dict(episode=episode,task=entry['task'],threshold=threshold,colors=colors,
                      steps=len(rows),first_chunk_hash=chunk_hash, ordered_lift_step=lifted,
                      ordered_place_step=placed, any_lift=lifts.any(axis=0).tolist(),
                      final_goals=goals[-1].tolist(), success=success)
        temporary = OUT/(stem+'.tmp')
        temporary.write_text(json.dumps(result,indent=2))
        temporary.replace(OUT/(stem+'.json'))
        print(episode,threshold,lifted,placed,success,flush=True)
        return result
    finally:
        env.close()


def main():
    policy = SmolVLAPolicy.from_pretrained(str(CHECKPOINT)).float().cuda().eval()
    pre,post = make_pre_post_processors(policy.config,pretrained_path=str(CHECKPOINT))
    ids = META['validation_rollout_episode_ids']
    entries = {e['episode_index']:e for e in META['episodes']}
    assert len(set(ids)) == 10
    for ei in [v for pair in zip(ids[:5], ids[5:], strict=True) for v in pair]:
        entry = entries[ei]
        assert entry['split']=='validation'
        with h5py.File(Path(META['raw_source'])/entry['source_file']) as f:
            rec = json.loads(f.attrs['record'])
            cfg = OUT/f'config_{ei}.json'
            cfg.write_text(f.attrs['config'])
            state0 = f['state'][0]
            ims0 = [f['obs/'+c+'_image'][0] for c in CAMERAS]
        torch.manual_seed(META['seed']+ei)
        noises = [policy.model.sample_noise((1,50,policy.config.max_action_dim),'cuda') for _ in range(72)]
        hashes = []
        for threshold in (0.,.1):
            path=OUT/f'{ei}_{threshold:.1f}.json'
            result=json.loads(path.read_text()) if path.exists() else simulate(policy,pre,post,entry,rec,ims0,state0,cfg,noises,threshold)
            hashes.append(result['first_chunk_hash'])
        assert hashes[0]==hashes[1]
    print('COMPLETE',flush=True)

if __name__=='__main__':
    main()
