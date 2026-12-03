"""Reproducible, task-balanced Expert-only baseline on the converted five-block data.

Preparation never modifies the dataset. Production waits for its complete conversion
audit; --smoke is an explicitly separate disposable update/serialization check.
"""
import argparse
import collections
import csv
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler, default_collate

ROOT = Path('var/custom_goal_pair/lerobot_75mm_276')
SCENARIOS = Path('var/custom_goal_pair/scenarios_fixed_order_75mm_138ep')
REVISION = 'd9f33c94a60fb382c90dea2164c96845bd955e28'
SEED = 20261118


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def prepare(output):
    import pyarrow.parquet as pq
    output.mkdir(parents=True, exist_ok=False)
    conversion = json.loads((ROOT / 'conversion_manifest.json').read_text())
    plans = {}
    for number, task in enumerate(('slot', 'stack'), 1):
        rows = list(csv.DictReader((SCENARIOS / f'Task{number}_138ep_Scenario.csv').open(encoding='utf-8-sig')))
        for episode in range(1, 139):
            # Group identical occupied zone sets, even if colors/micro offsets differ.
            plans[task, episode] = tuple(sorted(r['배치 구역'] for r in rows if int(r['에피소드']) == episode))
    groups = collections.defaultdict(list)
    for e in conversion['episodes']:
        groups[plans[e['task'], e['scenario_episode']]].append(e)
    assert len(groups) == 46 and all(len(g) == 6 for g in groups.values())
    keys = sorted(groups)
    selected = set(np.random.default_rng(SEED).choice(len(keys), 5, replace=False).tolist())
    val_groups = {keys[i] for i in selected}
    episodes, start = [], 0
    for e in conversion['episodes']:
        key = plans[e['task'], e['scenario_episode']]
        episodes.append({**e, 'start': start, 'end': start + e['frames'],
                         'zone_group': list(key), 'split': 'validation' if key in val_groups else 'train'})
        start += e['frames']
    counts = {s: {t: sum(e['split'] == s and e['task'] == t for e in episodes)
                  for t in ('slot', 'stack')} for s in ('train', 'validation')}
    assert counts == {'train': {'slot': 123, 'stack': 123}, 'validation': {'slot': 15, 'stack': 15}}
    train_ids = {e['episode_index'] for e in episodes if e['split'] == 'train'}
    tables = [pq.read_table(p, columns=['episode_index', 'action', 'observation.state'])
              for p in sorted((ROOT / 'data').rglob('*.parquet'))]
    stats = {}
    for key in ('action', 'observation.state'):
        chunks = []
        for table in tables:
            ids = table['episode_index'].to_numpy()
            mask = np.isin(ids, list(train_ids))
            chunks.append(np.asarray(table[key].to_pylist(), dtype=np.float64)[mask])
        values = np.concatenate(chunks)
        stats[key] = {name: getattr(values, name)(axis=0).tolist() for name in ('mean', 'std', 'min', 'max')}
        stats[key]['count'] = [len(values)]
    manifest = {'dataset_root': str(ROOT.resolve()), 'repo_id': conversion['repo_id'],
                'raw_source': conversion['source'], 'base_revision': REVISION, 'seed': SEED,
                'conversion_manifest_sha256': hashlib.sha256((ROOT / 'conversion_manifest.json').read_bytes()).hexdigest(),
                'group_rule': 'same unordered set of five occupied zones stays in one split across both tasks; ignore yaw/micro/color assignment',
                'counts': counts, 'episodes': episodes, 'train_only_stats': stats,
                'test_layout_seeds_reserved': list(range(900001, 900041)),
                'test_note': 'reserved for later independent random-layout rollout, not used by this trainer',
                'validation_rollout_episode_ids': [e['episode_index'] for task in ('slot', 'stack')
                    for e in [x for x in episodes if x['task'] == task and x['split'] == 'validation'][:5]]}
    write_json(output / 'split.json', manifest)
    print(json.dumps({'counts': counts, 'train_frames': stats['action']['count'][0], 'groups': len(groups)}), flush=True)


class BalancedBatches(Sampler):
    def __init__(self, episodes, steps, start=0):
        self.pools = {t: np.concatenate([np.arange(e['start'], e['end']) for e in episodes
                      if e['task'] == t and e['split'] == 'train']) for t in ('slot', 'stack')}
        self.steps, self.start = steps, start

    def __len__(self):
        return self.steps - self.start

    def __iter__(self):
        for step in range(self.start + 1, self.steps + 1):
            rng = np.random.default_rng([SEED, step])
            ids = np.stack([rng.choice(self.pools[t], 16) for t in ('slot', 'stack')], axis=1).reshape(-1)
            yield ids.tolist()


def configure():
    from huggingface_hub import snapshot_download
    from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
    base = snapshot_download('lerobot/smolvla_base', revision=REVISION, local_files_only=True)
    config = PreTrainedConfig.from_pretrained(base)
    config.input_features = {f'observation.images.camera{i}': PolicyFeature(type=FeatureType.VISUAL, shape=(3, 512, 512)) for i in (1, 2)}
    config.input_features['observation.state'] = PolicyFeature(type=FeatureType.STATE, shape=(8,))
    config.output_features = {'action': PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    config.freeze_vision_encoder = config.train_expert_only = config.train_state_proj = True
    config.device, config.chunk_size, config.n_action_steps = 'cuda', 50, 10
    config.empty_cameras = 0
    config.use_peft = False
    config.push_to_hub = False
    config.optimizer_lr, config.scheduler_decay_lr = 1e-4, 2.5e-6
    config.scheduler_warmup_steps, config.scheduler_decay_steps = 3000, 150000
    config.use_amp = True
    config.validate_features()
    return base, config


def validation(policy, pre, dataset, manifest):
    result = {}
    policy.eval()
    with torch.random.fork_rng(devices=[0]), torch.no_grad():
        for task in ('slot', 'stack'):
            torch.manual_seed(SEED + 1)
            ids = [int(i) for e in manifest['episodes'] if e['split'] == 'validation' and e['task'] == task
                   for i in np.linspace(e['start'], e['end'] - 1, 16, dtype=int)]
            losses = []
            for start in range(0, len(ids), 8):
                batch = pre(default_collate([dataset[i] for i in ids[start:start + 8]]))
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss, _ = policy(batch)
                losses.append(float(loss))
            result[task] = float(np.mean(losses))
    policy.train()
    return result


def train(output, smoke=False, resume=False, microbatch=8, allow_sampled_verification=False):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
    assert microbatch in (8, 16, 32)
    accumulation = 32 // microbatch
    manifest = json.loads((output / 'split.json').read_text())
    assert manifest['conversion_manifest_sha256'] == hashlib.sha256((ROOT / 'conversion_manifest.json').read_bytes()).hexdigest()
    if not smoke:
        from lerobot.grad_project.simulation.verify_five_block_conversion import verification_allows_training
        audit = json.loads((ROOT / 'conversion_verification.json').read_text())
        assert verification_allows_training(audit, len(manifest['episodes']), allow_sampled_verification)
    run = output / ('smoke' if smoke else 'train')
    run.mkdir(exist_ok=resume)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    base, config = configure()
    recovery = None
    if resume:
        recovery = torch.load(run / 'latest_optimizer.pt', map_location='cpu', weights_only=False)
        base = recovery['checkpoint']
    policy = SmolVLAPolicy.from_pretrained(base, config=config).float().cuda()
    trainable = {n: p for n, p in policy.named_parameters() if p.requires_grad}
    assert trainable and not any(n.startswith('model.vlm_with_expert.vlm.') for n in trainable)
    for module in ('state_proj', 'action_in_proj', 'action_out_proj', 'action_time_mlp_in', 'action_time_mlp_out'):
        assert f'model.{module}.weight' in trainable
    assert not any('lora_' in n for n in trainable)
    stats = {k: {s: torch.tensor(v) for s, v in d.items()} for k, d in manifest['train_only_stats'].items()}
    pre, post = make_smolvla_pre_post_processors(config, stats)
    dataset = LeRobotDataset(manifest['repo_id'], root=ROOT, video_backend='pyav',
                            delta_timestamps={'action': [i / 20 for i in range(50)]})
    assert len(dataset) == sum(e['frames'] for e in manifest['episodes'])
    opt = torch.optim.AdamW(list(trainable.values()), lr=1e-4, betas=(.9, .95), eps=1e-8, weight_decay=1e-10)
    start = 0
    if recovery:
        opt.load_state_dict(recovery['optimizer'])
        start = recovery['step']
        torch.set_rng_state(recovery['torch_rng'])
        torch.cuda.set_rng_state(recovery['cuda_rng'])
    steps = 8 if smoke else 150000
    loader = DataLoader(dataset, batch_sampler=BalancedBatches(manifest['episodes'], steps, start),
                        num_workers=4, prefetch_factor=1, persistent_workers=True,
                        multiprocessing_context='spawn', generator=torch.Generator().manual_seed(SEED))
    spec = {'base': 'lerobot/smolvla_base', 'revision': REVISION, 'steps': 150000, 'effective_batch': 32,
            'microbatch': microbatch, 'accumulation': accumulation, 'task_samples_per_step': {'slot': 16, 'stack': 16},
            'resumed_from_step': start,
            'allow_sampled_verification': allow_sampled_verification,
            'peak_lr': 1e-4, 'minimum_lr': 2.5e-6, 'warmup': 3000,
            'precision': 'FP32 master parameters + BF16 autocast', 'trainable_parameters': sum(p.numel() for p in trainable.values()),
            'trainable_names': list(trainable), 'pcgrad': False, 'lora': False, 'augmentation': False,
            'normalization': 'training episodes only; frozen for both tasks', 'chunk': 50, 'replan': 10,
            'offline_validation': '16 fixed frames per validation episode, fixed diffusion noise/time seed every 5000 steps',
            'rollout_validation': '5 held-out episodes per task every 25000 steps; separate from test seeds',
            'smoke_only': smoke}
    if resume and (run / 'run.json').exists():
        shutil.copy2(run / 'run.json', run / f'run_before_resume_{start}_{time.time_ns()}.json')
    write_json(run / 'run.json', spec)
    log = (run / 'metrics.jsonl').open('a', buffering=1)
    policy.train()
    probe = policy.model.action_out_proj.weight
    before = probe.detach().clone()
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for step, raw in enumerate(loader, start + 1):
        factor = step / 3000 if step <= 3000 else .025 + .975 * (1 + math.cos(math.pi * (step - 3000) / 147000)) / 2
        for group in opt.param_groups:
            group['lr'] = 1e-4 * factor
        opt.zero_grad(set_to_none=True)
        loss_total = 0.
        for offset in range(0, 32, microbatch):
            batch = pre({k: v[offset:offset+microbatch] for k, v in raw.items()})
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, _ = policy(batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at {step}')
            (loss / accumulation).backward()
            loss_total += float(loss.detach()) / accumulation
        if step == start + 1:
            assert all(p.grad is None for n, p in policy.named_parameters() if n.startswith('model.vlm_with_expert.vlm.'))
            for module in ('state_proj', 'action_in_proj', 'action_out_proj'):
                grad = trainable[f'model.{module}.weight'].grad
                assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, module
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in trainable.items() if '.lm_expert.' in n)
        norm = torch.nn.utils.clip_grad_norm_(list(trainable.values()), 10., error_if_nonfinite=True)
        opt.step()
        if step == start + 1 or step % 20 == 0 or step == steps:
            elapsed = time.monotonic() - started
            record = {'step': step, 'loss': loss_total, 'lr': opt.param_groups[0]['lr'], 'grad_norm': float(norm),
                      'elapsed_s': elapsed, 'eta_s': elapsed / (step-start) * (150000-step),
                      'peak_allocated_gib': torch.cuda.max_memory_allocated()/1024**3,
                      'microbatch': microbatch, 'accumulation': accumulation,
                      'action_output_weight_change': float((probe.detach()-before).abs().max())}
            log.write(json.dumps(record)+'\n'); write_json(run / 'status.json', record)
            print(json.dumps(record), flush=True)
        if (step % 5000 == 0 or step == steps) and not smoke:
            record = {'step': step, 'validation': validation(policy, pre, dataset, manifest)}
            log.write(json.dumps(record)+'\n'); print(json.dumps(record), flush=True)
        if step % 10000 == 0 or step % 25000 == 0 or step == steps:
            if shutil.disk_usage(run).free < 8*1024**3:
                raise RuntimeError('Less than 8GiB free; stopping without deleting checkpoints')
            checkpoint = run / 'checkpoints' / f'{step:06d}' / 'pretrained_model'
            policy.save_pretrained(checkpoint); pre.save_pretrained(checkpoint); post.save_pretrained(checkpoint)
            state = {'step': step, 'checkpoint': str(checkpoint.resolve()), 'optimizer': opt.state_dict(),
                     'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state()}
            torch.save(state, run / 'latest_optimizer.tmp'); (run / 'latest_optimizer.tmp').replace(run / 'latest_optimizer.pt')
        if not smoke and step % 25000 == 0:
            from lerobot.grad_project.simulation.evaluate_five_block_baseline import evaluate
            with torch.random.fork_rng(devices=[0]):
                evaluate(policy, pre, post, manifest, run / f'rollout_{step:06d}')
            policy.train()
    if smoke:
        assert (probe.detach()-before).abs().max() > 0
        # Verify the serialized processors reverse the seven native OSC dimensions.
        native = raw['action'][:8].clone()
        processed = pre({k: v[:8] for k,v in raw.items()})
        torch.testing.assert_close(post(processed['action']), native, atol=1e-6, rtol=1e-5)
        from lerobot.policies.factory import make_pre_post_processors
        loaded_pre, loaded_post = make_pre_post_processors(policy_cfg=config, pretrained_path=checkpoint)
        torch.testing.assert_close(loaded_post(loaded_pre({k:v[:8] for k,v in raw.items()})['action']), native, atol=1e-6, rtol=1e-5)
    write_json(run / 'complete.json', {'steps': steps, 'checkpoint': str(checkpoint), 'smoke_only': smoke})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--wait-for-verification', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--microbatch', type=int, choices=(8, 16, 32), default=8)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.output)
        return
    if args.wait_for_verification:
        assert (args.output/'smoke/complete.json').exists(), 'GPU smoke test must pass before queueing'
        assert (args.output/'rollout_smoke/summary.json').exists(), 'Rollout interface smoke test must pass before queueing'
        while not (ROOT/'conversion_verification.json').exists():
            state = Path('var/custom_goal_pair/collection_75mm_final.status').read_text().strip()
            if state.startswith(('ERROR', 'INCOMPLETE')):
                raise RuntimeError(state)
            verifier_pid = int(Path('var/custom_goal_pair/collection_75mm_final.pid').read_text())
            os.kill(verifier_pid, 0)
            write_json(args.output/'queue_status.json', {'state': 'WAITING_FOR_DATA_VERIFICATION', 'conversion': state, 'pid': os.getpid()})
            time.sleep(30)
        write_json(args.output/'queue_status.json', {'state': 'TRAINING', 'pid': os.getpid()})
    train(args.output, args.smoke, args.resume, args.microbatch)
    if args.wait_for_verification:
        write_json(args.output/'queue_status.json', {'state': 'COMPLETE', 'pid': os.getpid()})


if __name__ == '__main__':
    main()
