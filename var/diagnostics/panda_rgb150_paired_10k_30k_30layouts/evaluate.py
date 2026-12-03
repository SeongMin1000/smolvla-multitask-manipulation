"""Paired closed-loop evaluation on 30 balanced, previously unused layout seeds."""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.grad_project.training import train_panda_rgb_pair as train

OUT = Path(__file__).resolve().parent
STEPS = (10000, 30000)
SEEDS = range(126, 156)

def run(checkpoint, task):
    assert checkpoint in STEPS and task in train.TASKS
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.15)
    ds = train.base.LeRobotDataset("local/panda_rgb_shuffled_150", root=train.ROOT, video_backend="pyav",
                                   delta_timestamps={"action":[i/20 for i in range(50)]})
    policy = train.base.load_hybrid_checkpoint(train.RUN / "checkpoints" / f"{checkpoint:06}").eval()
    pre, post = train.base.make_smolvla_pre_post_processors(policy.config, ds.meta.stats)
    for seed in SEEDS:
        path = OUT / "rows" / f"{checkpoint}-{task}-{seed}.json"
        if path.exists():
            continue
        start = time.monotonic()
        random.seed(train.SEED + seed)
        np.random.seed(train.SEED + seed)
        row = train.rollout(policy, pre, post, seed, task)
        row.update(checkpoint=checkpoint, elapsed_s=round(time.monotonic()-start, 2))
        candidate = path.with_suffix(".partial")
        candidate.write_text(json.dumps(row, indent=2)+"\n")
        candidate.replace(path)
        print(seed, checkpoint, task, row["success"], row["elapsed_s"], flush=True)

if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
