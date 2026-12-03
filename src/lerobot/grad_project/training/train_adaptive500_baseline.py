"""New500EP Expert-only baseline; keeps old276EP model and split untouched."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np

from lerobot.grad_project.training import train_five_block_baseline as baseline


def select_validation_groups(groups, seed=20261120, per_task=25):
    """Exact task counts without splitting any shared occupied-zone set."""
    keys = sorted(groups)
    permutation = np.random.default_rng(seed).permutation(len(keys))
    reachable = {(0, 0): ()}
    for i in permutation:
        key = keys[int(i)]
        counts = tuple(sum(e['task'] == t for e in groups[key]) for t in ('slot', 'stack'))
        for old, selected in list(reachable.items()):
            new = (old[0] + counts[0], old[1] + counts[1])
            if max(new) <= per_task and new not in reachable:
                reachable[new] = (*selected, key)
        if (per_task, per_task) in reachable:
            return set(reachable[per_task, per_task])
    raise ValueError('Cannot reserve requested task counts without zone-group leakage')


def prepare(root, output, allow_sampled_verification=False):
    import pyarrow.parquet as pq
    from lerobot.grad_project.simulation.verify_five_block_conversion import verification_allows_training
    conversion = json.loads((root / 'conversion_manifest.json').read_text())
    audit = json.loads((root / 'conversion_verification.json').read_text())
    assert verification_allows_training(audit, 500, allow_sampled_verification)
    assert conversion['fps'] == 20 and len(conversion['episodes']) == 500
    source = Path(conversion['source'])
    groups, keys = collections.defaultdict(list), {}
    for e in conversion['episodes']:
        raw = json.loads((source / e['source_file']).with_suffix('.json').read_text())
        assert raw['success'] and raw['task'] == e['task']
        key = tuple(sorted(v['zone_id'] for v in raw['episode_plan']['layout'].values()))
        assert len(key) == len(set(key)) == 5
        keys[e['episode_index']] = key
        groups[key].append(e)
    held = select_validation_groups(groups)
    episodes, offset = [], 0
    for e in conversion['episodes']:
        key = keys[e['episode_index']]
        episodes.append({**e, 'start': offset, 'end': offset + e['frames'],
                         'zone_group': list(key), 'split': 'validation' if key in held else 'train'})
        offset += e['frames']
    counts = {s: {t: sum(e['split'] == s and e['task'] == t for e in episodes)
                  for t in ('slot', 'stack')} for s in ('train', 'validation')}
    assert counts == {'train': {'slot': 225, 'stack': 225}, 'validation': {'slot': 25, 'stack': 25}}
    ids = [e['episode_index'] for e in episodes if e['split'] == 'train']
    values = {'action': [], 'observation.state': []}
    for path in sorted((root / 'data').rglob('*.parquet')):
        table = pq.read_table(path, columns=['episode_index', *values])
        mask = np.isin(table['episode_index'].to_numpy(), ids)
        for key in values:
            values[key].append(np.asarray(table[key].to_pylist(), dtype=np.float64)[mask])
    stats = {}
    for key, chunks in values.items():
        array = np.concatenate(chunks)
        stats[key] = {name: getattr(array, name)(axis=0).tolist() for name in ('mean', 'std', 'min', 'max')}
        stats[key]['count'] = [len(array)]
    manifest = dict(dataset_root=str(root.resolve()), repo_id=conversion['repo_id'],
                    raw_source=str(source), base_revision=baseline.REVISION, seed=20261120,
                    conversion_manifest_sha256=hashlib.sha256((root / 'conversion_manifest.json').read_bytes()).hexdigest(),
                    group_rule='same unordered five-zone set kept together across both tasks; ignores yaw/micro/color',
                    counts=counts, episodes=episodes, train_only_stats=stats,
                    validation_rollout_episode_ids=[e['episode_index'] for t in ('slot', 'stack')
                        for e in [x for x in episodes if x['split'] == 'validation' and x['task'] == t][:5]],
                    test_note='No independent test claimed; reserve new layouts before final evaluation')
    output.mkdir(parents=True, exist_ok=False)
    baseline.write_json(output / 'split.json', manifest)
    print(json.dumps(dict(counts=counts, groups=len(groups), train_frames=stats['action']['count'][0])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--allow-sampled-verification', action='store_true')
    args = parser.parse_args()
    baseline.ROOT, baseline.SEED = args.dataset_root, 20261120
    if args.prepare:
        prepare(args.dataset_root, args.output, args.allow_sampled_verification)
    else:
        baseline.train(args.output, smoke=args.smoke, resume=args.resume, microbatch=32,
                       allow_sampled_verification=args.allow_sampled_verification)


if __name__ == '__main__':
    main()
