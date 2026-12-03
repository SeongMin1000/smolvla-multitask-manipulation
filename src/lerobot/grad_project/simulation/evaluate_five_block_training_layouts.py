"""Evaluate a frozen checkpoint on preselected training layouts, without fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from lerobot.grad_project.simulation.evaluate_five_block_baseline import evaluate
from lerobot.grad_project.training.train_five_block_baseline import write_json
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def select_episodes(manifest):
    """Choose five training groups before observing outcomes; one EP/task/group."""
    entries = [e for e in manifest['episodes'] if e['split'] == 'train']
    groups = sorted({tuple(e['zone_group']) for e in entries})
    rng = np.random.default_rng(manifest['seed'] + 100000)
    selected = [groups[int(i)] for i in rng.choice(len(groups), 5, replace=False)]
    ids = []
    for task in ('slot', 'stack'):
        for group in selected:
            pool = sorted(e['episode_index'] for e in entries
                          if e['task'] == task and tuple(e['zone_group']) == group)
            ids.append(int(rng.choice(pool)))
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--checkpoint-step', type=int, default=100000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists(), 'Do not overwrite or selectively rerun results'
    manifest = json.loads((args.run / 'split.json').read_text())
    ids = select_episodes(manifest)
    checkpoint = args.run / f'train/checkpoints/{args.checkpoint_step:06d}/pretrained_model'
    plan = {'checkpoint': str(checkpoint.resolve()), 'checkpoint_step': args.checkpoint_step,
            'selection_seed': manifest['seed'] + 100000, 'episode_ids': ids,
            'selection': 'five random training zone groups, one random episode/task/group; no outcome filtering',
            'split': 'train', 'max_steps': 3600, 'chunk': 50, 'replan': 10,
            'split_sha256': hashlib.sha256((args.run / 'split.json').read_bytes()).hexdigest(),
            'weights_sha256': hashlib.file_digest((checkpoint / 'model.safetensors').open('rb'), 'sha256').hexdigest(),
            'started_at': time.time()}
    write_json(args.output.with_suffix('.plan.json'), plan)
    print(json.dumps(plan), flush=True)
    torch.set_num_threads(2)
    policy = SmolVLAPolicy.from_pretrained(str(checkpoint)).float().cuda().eval()
    assert policy.config.chunk_size == 50 and policy.config.n_action_steps == 10
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(checkpoint))
    result = evaluate(policy, pre, post, manifest, args.output, split='train', episode_ids=ids)
    write_json(args.output / 'provenance.json', {**plan, 'finished_at': time.time()})
    print(json.dumps({'complete': True, 'rates': result['rates']}), flush=True)


if __name__ == '__main__':
    main()
