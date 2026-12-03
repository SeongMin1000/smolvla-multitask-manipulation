#!/usr/bin/env python3
"""Paired, in-sample action generation for 865 and matched 755 ON/OFF.

Recorded observations are supplied at every anchor: this is not closed-loop
rollout evaluation. Joint-angle errors do not measure robot success rates.
"""

import argparse
import csv
import gc
import hashlib
import json
import logging
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_smolvla_gradient_conflict import (
    TASK1_EPISODE_RANGES, TASK2_EPISODE_RANGES, prepare_torch_batch, resolve_local_path,
)
from analyze_smolvla_transport_direction import COLORS, JOINTS, release_frame, table
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def summarize(out):
    data = pd.read_csv(out / 'predictions.csv')
    keys = ['source', 'task', 'phase', 'color', 'episode']
    metrics = ['arm_rmse_deg', 'arm_mae_deg', 'gripper_mae_deg', 'pan_bias_deg']
    episode = data.groupby(['model'] + keys, as_index=False)[metrics].mean()
    episode.to_csv(out / 'episode_scores.csv', index=False)
    cells = episode.groupby(['model', 'source', 'task', 'phase', 'color'], as_index=False)[metrics].mean()
    cells.to_csv(out / 'summary_by_color.csv', index=False)
    macro = cells.groupby(['model', 'source', 'task', 'phase'], as_index=False)[metrics].mean()
    macro.to_csv(out / 'summary_macro.csv', index=False)
    paired = []
    rng = np.random.default_rng(20261015)
    for left, right in [('755_ON', '755_OFF'), ('755_ON', '865'), ('755_OFF', '865')]:
        a = episode[episode.model == left].drop(columns='model')
        b = episode[episode.model == right].drop(columns='model')
        joined = a.merge(b, on=keys, suffixes=('_left', '_right'), validate='one_to_one')
        for group, part in joined.groupby(['source', 'task', 'phase']):
            color_deltas, resamples = [], []
            for _, color in part.groupby('color'):
                delta = color.arm_rmse_deg_left.to_numpy() - color.arm_rmse_deg_right.to_numpy()
                color_deltas.append(delta.mean())
                resamples.append(rng.choice(delta, (5000, len(delta)), replace=True).mean(axis=1))
            if group[0] == 'clean':
                # Five colors share a physical episode: resample them together.
                clustered = part.assign(delta=part.arm_rmse_deg_left-part.arm_rmse_deg_right).pivot(
                    index='episode', columns='color', values='delta'
                ).to_numpy()
                draws = clustered[rng.integers(0, len(clustered), (5000, len(clustered)))]
                bootstrap = np.nanmean(draws, axis=1).mean(axis=1)
            else:
                bootstrap = np.mean(resamples, axis=0)
            left_mean = part.groupby('color').arm_rmse_deg_left.mean().mean()
            right_mean = part.groupby('color').arm_rmse_deg_right.mean().mean()
            paired.append(dict(source=group[0], task=group[1], phase=group[2], left=left, right=right,
                               left_rmse=left_mean, right_rmse=right_mean,
                               delta_left_minus_right=np.mean(color_deltas),
                               ci_low=np.quantile(bootstrap, .025), ci_high=np.quantile(bootstrap, .975),
                               percent_change=100*(left_mean/right_mean-1),
                               episode_color_pairs=len(part)))
    pd.DataFrame(paired).to_csv(out / 'paired_comparisons.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', action='append', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--clean-episodes-per-task', type=int, default=20)
    parser.add_argument('--branch-episodes-per-color', type=int, default=10)
    parser.add_argument('--noise-repeats', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', force=True)
    torch.set_num_threads(8)
    models = [value.split('=', 1) for value in args.model]
    clean_id = 'eslab1234/smolvla_rwfm_general_masked575_topgrasp_755ep_v1'
    t1_id = 'eslab1234/smolvla_task1_hil_575_285k_v4_120ep_trimmed_merged'
    t2_id = 'eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged'
    roots = {'clean': Path(clean_id), 'branch_t1': resolve_local_path(t1_id), 'branch_t2': resolve_local_path(t2_id)}
    parts = {}
    for source, root in roots.items():
        raw = table(root)
        if source == 'clean':
            raw = raw[raw.episode_index < 575]
        parts[source] = {int(ep): part.sort_values('frame_index') for ep, part in raw.groupby('episode_index')}
        del raw
    masks = json.loads((roots['clean'] / 'meta/rwfm_learn_segments.json').read_text())['episodes']
    historical = json.loads(subprocess.check_output(['git', 'show', '71c125aa3:project/config/runtime.json']))
    observe = np.array([historical['poses']['observe'][k] for k in JOINTS])
    old_hover = np.array([historical['poses']['stack_hover'][k] for k in JOINTS])
    new_hover = old_hover.copy()
    new_hover[0] = 1
    rng = np.random.default_rng(args.seed)
    plan, skipped = [], []

    def add(source, task, ep, color, phase, start, stop, hover_reference='n/a'):
        # Inclusive end; valid chunk horizon never crosses the phase boundary.
        part = parts[source][ep]
        action = np.stack(part.action)
        stop = min(int(stop), len(action)-1)
        if stop-int(start) < 10:
            skipped.append(dict(source=source, task=task, episode=ep, color=color, phase=phase, reason='short_phase'))
            return
        for anchor, fraction in enumerate([.25, .60]):
            frame = int(start) + int(fraction*(stop-int(start)))
            horizon = min(50, stop-frame+1)
            for repeat in range(args.noise_repeats):
                plan.append(dict(source=source, task=task, episode=ep, color=color, phase=phase,
                                 anchor=anchor, frame=frame, index=int(part.iloc[frame]['index']),
                                 horizon=horizon, repeat=repeat, seed=args.seed+1009*len(plan),
                                 hover_reference=hover_reference, reference=action[frame:frame+horizon].tolist()))

    def add_placement(source, task, ep, color, start, stop):
        action = np.stack(parts[source][ep].action)
        release = release_frame(action, int(start), int(stop), observe)
        if release is None:
            skipped.append(dict(source=source, task=task, episode=ep, color=color, phase='placement', reason='no_release_detected'))
            return
        if task == 'Task1':
            add(source, task, ep, color, 'placement', start, release)
        else:
            candidates = [old_hover] if source == 'clean' else [old_hover, new_hover]
            distances = [np.sqrt(((action[int(start):release+1, :5]-pose)**2).mean(axis=1)) for pose in candidates]
            which = int(np.argmin([d.min() for d in distances]))
            hover = int(start)+int(np.argmin(distances[which]))
            reference = 'historical' if which == 0 else 'updated'
            add(source, task, ep, color, 'transport', start, hover, reference)
            add(source, task, ep, color, 'stack', hover, release, reference)

    for task, lo, hi in [('Task1', 0, 353), ('Task2', 353, 575)]:
        for ep in sorted(rng.choice(np.arange(lo, hi), args.clean_episodes_per_task, replace=False).tolist()):
            for cycle in masks[str(ep)]['cycles']:
                color = COLORS[cycle['cycle_index']-1]
                add('clean', task, ep, color, 'approach_grasp', cycle['observe_start_frame'], cycle['mask_start_frame']-1)
                add_placement('clean', task, ep, color, cycle['mask_start_frame'], cycle['mask_end_frame'])
    for source, task, ranges in [('branch_t1', 'Task1', TASK1_EPISODE_RANGES), ('branch_t2', 'Task2', TASK2_EPISODE_RANGES)]:
        for color in COLORS:
            lo, hi = ranges[color]
            for ep in sorted(rng.choice(np.arange(lo, hi+1), args.branch_episodes_per_color, replace=False).tolist()):
                add_placement(source, task, ep, color, 5, len(parts[source][ep]))

    config = vars(args).copy()
    config['output_dir'] = str(args.output_dir)
    manifest = dict(config=config, plan=plan, skipped=skipped,
                    evaluation_scope='In-sample recorded-observation action prediction; not held-out or closed-loop.',
                    uncertainty_scope='Paired physical-episode bootstrap; Clean colors resampled together, branch stratified by color; one training seed.',
                    phase_definition='Heuristic gripper release and exact/nearest recorded hover; horizon clipped to phase.')
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    (args.output_dir / 'evaluator.py').write_bytes(Path(__file__).read_bytes())
    if args.plan_only:
        print(pd.DataFrame(plan).groupby(['source', 'task', 'phase', 'color']).size().to_string())
        print('Skipped phases:', skipped)
        return
    datasets = {key: LeRobotDataset(identifier, root=roots[key], return_uint8=True,
                                   delta_timestamps={'action': [i/30 for i in range(50)]})
                for key, identifier in [('clean', clean_id), ('branch_t1', t1_id), ('branch_t2', t2_id)]}
    fields = ['model', 'source', 'task', 'phase', 'color', 'episode', 'anchor', 'frame', 'horizon', 'repeat', 'seed',
              'hover_reference', 'arm_rmse_deg', 'arm_mae_deg', 'gripper_mae_deg', 'pan_bias_deg']
    logging.info('Fixed evaluation plan: %d chunks per model; skipped %d phases', len(plan), len(skipped))
    with (args.output_dir / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for label, checkpoint in models:
            logging.info('Loading %s: %s', label, checkpoint)
            policy = SmolVLAPolicy.from_pretrained(checkpoint).to(args.device).eval()
            processor, postprocessor = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=checkpoint)
            chunks = []
            for start in range(0, len(plan), args.batch_size):
                current = plan[start:start+args.batch_size]
                raw = [datasets[p['source']][p['index']] for p in current]
                batch = prepare_torch_batch(raw, processor, torch.device(args.device))
                batch.pop('action', None)
                noise = torch.stack([torch.randn(50, 32, generator=torch.Generator().manual_seed(p['seed'])) for p in current]).to(args.device)
                policy.reset()
                with torch.inference_mode():
                    prediction = postprocessor(policy.predict_action_chunk(batch, noise=noise)).cpu().numpy()
                if not np.isfinite(prediction).all():
                    raise ValueError('Non-finite prediction')
                chunks.append(prediction)
                for item, predicted in zip(current, prediction, strict=True):
                    error = predicted[:item['horizon']]-np.array(item['reference'])
                    row = {k: item[k] for k in fields if k in item}
                    row.update(model=label, arm_rmse_deg=float(np.sqrt((error[:, :5]**2).mean())),
                               arm_mae_deg=float(np.abs(error[:, :5]).mean()),
                               gripper_mae_deg=float(np.abs(error[:, 5]).mean()), pan_bias_deg=float(error[:, 0].mean()))
                    writer.writerow(row)
                stream.flush()
                if start % (args.batch_size*10) == 0:
                    logging.info('%s %d/%d', label, min(start+args.batch_size, len(plan)), len(plan))
            np.savez_compressed(args.output_dir / f'{label}_actions.npz', predictions=np.concatenate(chunks))
            del policy, processor, postprocessor, batch, noise, prediction, chunks
            gc.collect()
            torch.cuda.empty_cache()
    summarize(args.output_dir)
    (args.output_dir / 'COMPLETE').write_text('All three checkpoints evaluated; no optimizer updates or robot rollout.\n')


if __name__ == '__main__':
    main()
