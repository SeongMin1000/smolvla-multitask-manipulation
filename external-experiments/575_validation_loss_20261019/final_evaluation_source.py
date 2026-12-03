#!/usr/bin/env python3
"""Fixed episode-held-out FM losses for the matched575 full-FT experiment.

No training, augmentation, rollout or checkpoint selection from training loss.
Primary:24 equally spaced frames per reserved episode, four fixed FM draws.
Secondary:previously locked placement/descent anchors, reported separately.
"""

import argparse
import copy
import gc
import hashlib
import json
import logging
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path('/home/eslab/lerobot')
sys.path.insert(0, str(ROOT/'project/scripts/tools'))
from analyze_smolvla_gradient_conflict import prepare_torch_batch
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from probe_smolvla_prompt_conditioning import sha, tensor_fingerprint, write
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

PAIR = ROOT/'outputs/train/smolvla_575base_original865_fullft_pcgrad_pair_10k_20261019'
KEYS = ['model', 'source', 'task', 'protocol', 'episode', 'color']


def fixed_draw(index, draw):
    """CPU explicit noise and inverse-CDF Beta(1.5,1), independent of model RNG."""
    g = torch.Generator().manual_seed(91_000_019 + int(index)*17 + draw)
    noise = torch.randn(50, 32, generator=g)
    time_value = torch.rand((), generator=g).pow(1/1.5)*.999 + .001
    return noise, time_value


def reduce_losses(losses, valid, focus):
    # Real6-axis FM MSE:exclude32-axis padding and episode-end padding.
    losses = losses[:, :, :6]
    counts = valid.sum(1)*6
    focus_counts = (valid & focus).sum(1)*6
    assert bool((counts > 0).all()) and bool((focus_counts > 0).all())
    full = (losses*valid.unsqueeze(-1)).sum((1, 2))/counts
    focused = (losses*(valid & focus).unsqueeze(-1)).sum((1, 2))/focus_counts
    return full, focused, counts, focus_counts


def build_plan(manifest, episodes, phase_plan):
    excluded = set(manifest['excluded_episodes'])
    color_map = {}
    for group in phase_plan['groups'].values():
        for c in group:
            if c['source'] == 'Task1_branch':
                color_map[c['episode']+625] = c['color']
            elif c['source'] == 'Original865_Task2':
                color_map[c['episode']] = c['color']
    contexts = []
    for ep in sorted(excluded):
        row = episodes.loc[ep]
        begin, end = int(row.dataset_from_index), int(row.dataset_to_index)
        # Midpoints of24 equal episode intervals, including short near-end chunks.
        frames = np.floor((np.arange(24)+.5)*(end-begin)/24).astype(int)
        assert len(set(frames)) == 24
        source = 'clean' if ep < 575 else 'Task1_branch' if ep < 745 else 'Original865_Task2'
        for frame in frames:
            contexts.append(dict(source=source, episode=ep, color=color_map.get(ep, 'ALL'),
                protocol='uniform_episode', index=begin+int(frame), frame=int(frame),
                focus_start=0, focus_end=50))
    seen = set()
    for group in phase_plan['groups'].values():
        for c in group:
            if c['dataset'] != 'original':
                continue
            ep = c['episode'] + (625 if c['source'] == 'Task1_branch' else 0)
            assert ep in excluded
            key = (c['source'], ep, c['color'], c['protocol'], c['frame'])
            if key in seen:
                continue
            seen.add(key)
            if c['protocol'] == 'full_descent_refresh':
                start, end = 0, c['horizon']
            else:
                end = c['release_frame']-c['frame']+1
                start = max(0, end-15)
            assert 0 <= start < end <= 50, (c, start, end)
            contexts.append(dict(source=c['source'], episode=ep, color=c['color'],
                protocol=c['protocol'], index=c['load_index'], frame=c['frame'],
                focus_start=start, focus_end=end))
    return contexts


def summarize(out):
    frame = pd.concat([pd.read_csv(p) for p in sorted(out.glob('*_samples.csv'))], ignore_index=True)
    frame.to_csv(out/'sample_losses.csv', index=False)
    # Four stochastic draws first, then valid-action-weighted sampled frames per episode.
    records = []
    for key, group in frame.groupby(KEYS):
        records.append(dict(zip(KEYS, key), fm_loss=float(np.average(group.fm_loss, weights=group.valid_axes)),
            focused_fm_loss=float(np.average(group.focused_fm_loss, weights=group.focus_axes)),
            contexts=group.context.nunique()))
    episode = pd.DataFrame(records)
    episode.to_csv(out/'episode_losses.csv', index=False)
    colors = episode.groupby(KEYS[:4]+['color'], as_index=False)[['fm_loss', 'focused_fm_loss']].mean()
    colors.to_csv(out/'losses_by_color.csv', index=False)
    # Equal colors for branch cohorts; equal physical episodes for Clean.
    colors.groupby(KEYS[:4], as_index=False)[['fm_loss', 'focused_fm_loss']].mean().to_csv(out/'loss_summary.csv', index=False)
    paired = []
    pairs = [(f'{arm}_005000', f'{arm}_010000') for arm in ['OFF', 'GLOBAL']]
    pairs += [(f'OFF_{s:06d}', f'GLOBAL_{s:06d}') for s in [1000, 5000, 10000]]
    for left, right in pairs:
        m = episode[episode.model == left].merge(episode[episode.model == right],
            on=KEYS[1:], suffixes=('_left', '_right'), validate='one_to_one')
        for key, part in m.groupby(['source', 'task', 'protocol']):
            for metric in ['fm_loss', 'focused_fm_loss']:
                rng = np.random.default_rng(20261019)
                differences = part.assign(delta=part[f'{metric}_right']-part[f'{metric}_left'])
                if key[0] == 'clean':
                    # Five colors from the same physical demonstration stay together.
                    blocks = [differences.groupby('episode').delta.mean().to_numpy()]
                else:
                    blocks = [g.delta.to_numpy() for _, g in differences.groupby('color')]
                boots = np.stack([v[rng.integers(0, len(v), (5000, len(v)))].mean(1) for v in blocks]).mean(0)
                paired.append(dict(left=left, right=right, source=key[0], task=key[1], protocol=key[2],
                    metric=metric, delta=float(np.mean([v.mean() for v in blocks])),
                    ci_low=float(np.quantile(boots, .025)), ci_high=float(np.quantile(boots, .975)),
                    physical_episodes=part.episode.nunique()))
    pd.DataFrame(paired).to_csv(out/'paired_loss_changes.csv', index=False)


def self_test():
    x = torch.full((2, 50, 32), 999.)
    x[0, :, :6] = 2.; x[1, :, :6] = 4.
    valid = torch.ones(2, 50, dtype=torch.bool); valid[1, 10:] = False
    focus = torch.zeros_like(valid); focus[:, :5] = True
    full, focused, counts, _ = reduce_losses(x, valid, focus)
    assert torch.equal(full, torch.tensor([2., 4.])) and torch.equal(full, focused)
    assert torch.equal(counts, torch.tensor([300, 60]))
    assert abs(float((full*counts).sum()/counts.sum())-7/3) < 1e-6
    a, t = fixed_draw(123, 0); b, u = fixed_draw(123, 0)
    assert torch.equal(a, b) and torch.equal(t, u)
    assert not torch.equal(a, fixed_draw(123, 1)[0]) and .001 <= t <= 1
    print('PASS: padded-axis/episode masks, valid-action weighting, fixed independent draws')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    if args.output_dir is None:
        p.error('--output-dir required')
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', force=True)
    logging.getLogger().addHandler(logging.FileHandler(out/'run.log'))
    torch.set_num_threads(8); torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    manifest = json.loads((PAIR/'experiment_manifest.json').read_text())
    episodes = pd.read_parquet(Path(manifest['data_root'])/'meta/episodes/chunk-000/file-000.parquet').set_index('episode_index')
    phase = json.loads((PAIR/'evaluation/fixed_evaluation_plan.json').read_text())
    contexts = build_plan(manifest, episodes, phase)
    models = {'BASE575': Path(manifest['parent'])}
    models.update({f'{arm}_{s:06d}': PAIR/arm/'checkpoints'/f'{s:06d}'/'pretrained_model'
                   for arm in ['OFF', 'GLOBAL'] for s in [1000, 5000, 10000]})
    write(out/'plan.json', dict(contexts=contexts, frames_per_episode=24, noise_draws=4,
        models={k:str(v) for k,v in models.items()}, seed_rule='91000019+global_frame_index*17+draw',
        precision='FP32 weights, BF16 autocast, fixed865 processor for every checkpoint',
        time_distribution='Beta(1.5,1)*.999+.001 via uniform inverse CDF',
        aggregation='Valid-action-weighted sampled frames per episode; equal episodes per color; equal colors per source/task/protocol. Task1 and Task2 sources stay separate.',
        uncertainty='Paired5000 episode bootstrap draws stratified by color. One training seed, exploratory intervals without multiplicity correction.',
        limitations=manifest['limitations'], augmentation=False,
        focus='Uniform:all50 valid actions. Descent:locked short horizon (up to5) through recorded opening frame. Release:15 frames ending inclusively at recorded opening; identical FK scoring windows.',
        phase_note='Loss evaluated at previously locked FK anchors; explicit FM noise/time differ from iterative sampling noise, but are fixed across checkpoints.'))
    shutil.copy2(__file__, out/'source.py')
    write(out/'status.json', dict(state='decoding_inputs', completed_models=0, total_models=7))
    ds = LeRobotDataset(manifest['dataset'], root=Path(manifest['data_root']), return_uint8=True,
        video_backend='torchcodec', delta_timestamps={'action':[i/30 for i in range(50)]})
    cache = {}
    for i, c in enumerate(contexts):
        index = c['index']
        if index not in cache:
            sample = ds[index]
            assert int(sample['episode_index']) == c['episode'] and int(sample['frame_index']) == c['frame']
            assert c['episode'] in manifest['excluded_episodes']
            cache[index] = sample
        c['task'] = f'Task{int(cache[index]["task_index"])+1}'
        if (i+1)%250 == 0:
            logging.info('Decoded %d/%d contexts (%d unique frames)', i+1, len(contexts), len(cache))
    write(out/'contexts.json', contexts)
    del ds; gc.collect()
    audits = {}; fingerprints = {}; total_started = time.monotonic()
    expanded = [(i, c, draw) for i,c in enumerate(contexts) for draw in range(4)]
    for label, path in models.items():
        start = time.monotonic(); before = sha(path/'model.safetensors')
        write(out/'status.json', dict(state='evaluating', model=label, completed_models=len(audits), total_models=7))
        policy = load_policy_preserving_checkpoint_dtype(path, 'cuda').float().eval()
        policy.requires_grad_(False)
        assert not policy.config.adapt_to_pi_aloha and policy.config.action_feature.shape == (6,)
        cfg = PreTrainedConfig.from_pretrained(manifest['processor'])
        for key in ['input_features', 'output_features', 'normalization_mapping']:
            setattr(policy.config, key, copy.deepcopy(getattr(cfg, key)))
        processor, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=manifest['processor'])
        rows = []; digest = hashlib.blake2b(digest_size=16); parity = None; repeat_error = None
        for first in range(0, len(expanded), 8):
            chunk = expanded[first:first+8]
            batch = prepare_torch_batch([cache[c['index']] for _,c,_ in chunk], processor, torch.device('cuda'))
            draws = [fixed_draw(c['index'], draw) for _,c,draw in chunk]
            noise = torch.stack([v[0] for v in draws]).cuda(); times = torch.stack([v[1] for v in draws]).cuda()
            focus = torch.zeros(len(chunk), 50, dtype=torch.bool, device='cuda')
            for j, (_,c,_) in enumerate(chunk):
                focus[j, c['focus_start']:c['focus_end']] = True
            digest.update(tensor_fingerprint([batch[k] for k in sorted(batch) if isinstance(batch[k], torch.Tensor)] + [noise,times]).encode())
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                images, masks = policy.prepare_images(batch)
                losses = policy.model(images, masks, batch['observation.language.tokens'],
                    batch['observation.language.attention_mask'], policy.prepare_state(batch),
                    policy.prepare_action(batch), noise=noise, time=times)
                full, focused, counts, fcounts = reduce_losses(losses, ~batch['action_is_pad'], focus)
                if first == 0:
                    native, _ = policy(batch, noise=noise, time=times, reduction='none')
                    again, _ = policy(batch, noise=noise, time=times, reduction='none')
                    parity = float((native-full).abs().max()); repeat_error = float((again-native).abs().max())
                    assert parity < 1e-6 and repeat_error == 0, (parity, repeat_error)
            assert bool(torch.isfinite(full).all()) and bool(torch.isfinite(focused).all())
            values = torch.stack([full, focused, counts, fcounts],1).float().cpu().numpy()
            for (context, c, draw), v in zip(chunk, values, strict=True):
                rows.append(dict(model=label, **c, context=context, noise_draw=draw,
                    fm_loss=float(v[0]), focused_fm_loss=float(v[1]), valid_axes=int(v[2]), focus_axes=int(v[3])))
            if (first//8+1)%100 == 0:
                logging.info('%s %d/%d batches', label, first//8+1, (len(expanded)+7)//8)
        pd.DataFrame(rows).to_csv(out/(label+'_samples.csv'), index=False)
        after = sha(path/'model.safetensors'); assert before == after
        fingerprints[label] = digest.hexdigest()
        assert len(set(fingerprints.values())) == 1, fingerprints
        audits[label] = dict(weight_sha256=before, unchanged=True, input_fingerprint=digest.hexdigest(),
            native_forward_max_abs=parity, repeat_max_abs=repeat_error, seconds=time.monotonic()-start,
            samples=len(rows))
        write(out/'validation.json', audits)
        logging.info('%s complete in %.1fs', label, time.monotonic()-start)
        del policy,processor,post,batch,losses,images,masks,noise,times; gc.collect(); torch.cuda.empty_cache()
    summarize(out)
    write(out/'status.json', dict(state='complete', completed_models=7, total_models=7,
        contexts=len(contexts), unique_frames=len(cache), reserved_episodes=56,
        seconds=time.monotonic()-total_started))
    (out/'COMPLETE').write_text('Fixed per-task validation loss evaluation complete. No training performed.\n')


if __name__ == '__main__':
    main()
