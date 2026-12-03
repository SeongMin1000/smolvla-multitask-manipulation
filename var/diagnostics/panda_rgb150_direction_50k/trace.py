"""Save block positions and finger contacts at each action of the fixed-checkpoint evaluation."""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from lerobot.grad_project.training import train_panda_rgb_pair as train

out = Path(sys.argv[4]).resolve() if len(sys.argv) > 4 else Path(__file__).resolve().parent
checkpoint = int(sys.argv[3]) if len(sys.argv) > 3 else 50000
task, shard = sys.argv[1], int(sys.argv[2])
assert task in train.TASKS and shard in (0, 1)
torch.set_num_threads(1)
torch.cuda.set_per_process_memory_fraction(.13)
torch.manual_seed(train.SEED)
ds = train.base.LeRobotDataset("local/panda_rgb_shuffled_150", root=train.ROOT, video_backend="pyav",
                              delta_timestamps={"action": [i/20 for i in range(50)]})
policy = train.base.load_hybrid_checkpoint(train.RUN / "checkpoints" / f"{checkpoint:06}").eval()
pre, post = train.base.make_smolvla_pre_post_processors(policy.config, ds.meta.stats)
view = train.view

def record_view(env):
    if not positions:
        real_step = env.step
        def step(action):
            result = real_step(action)
            positions.append([env.sim.data.body_xpos[env.body_ids[c]].copy() for c in train.COLORS])
            grasp.append([env._check_grasp(env.robots[0].gripper, env.blocks[c]) for c in train.COLORS])
            contact.append([env.check_contact(env.robots[0].gripper, env.blocks[c]) for c in train.COLORS])
            commands.append(action[-1])
            wrist.append(result[0]["robot0_eef_pos"].copy())
            return result
        env.step = step
        setup.update(half=env.half.tolist(), center=env.center.tolist(), table_z=env.cfg["table_z"])
    return view(env)

train.view = record_view
first = [152, 130, 127, 148]
for seed in (first + [i for i in range(126,156) if i not in first])[shard::2]:
    target = out / f"{seed}-{task}.npz"
    if target.exists():
        continue
    positions, grasp, contact, commands, wrist = [], [], [], [], []
    setup = {}
    random.seed(train.SEED + seed)
    np.random.seed(train.SEED + seed)
    row = train.rollout(policy, pre, post, seed, task)
    assert row["steps"] == len(positions)
    np.savez_compressed(target.with_suffix(".partial.npz"), pos=positions, grasp=grasp, contact=contact,
                        command=commands, wrist=wrist, meta=json.dumps(dict(**row, **setup, checkpoint=checkpoint)))
    target.with_suffix(".partial.npz").replace(target)
    print(seed, task, row["success"], len(positions), flush=True)
