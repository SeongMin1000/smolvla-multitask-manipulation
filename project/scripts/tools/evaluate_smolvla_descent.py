#!/usr/bin/env python3
"""Dense Task2 hover-to-release diagnostic, without transport or Task1.

All physical episodes are retained. Five-frame observation spacing gives a
nonoverlapping first-five-action score over every frame of the selected phase.
Longer-horizon scores use only the future portion before release plus two
confirmation frames. This is in-sample, recorded-observation inference, not a
closed-loop robot rollout. Joint errors are not Cartesian position errors.
"""

import argparse
import csv
import gc
import json
import logging
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_smolvla_gradient_conflict import TASK2_EPISODE_RANGES, prepare_torch_batch, resolve_local_path
from analyze_smolvla_transport_direction import COLORS, JOINTS, release_frame, table
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.configs.policies import PreTrainedConfig
from safetensors import safe_open


def load_policy_preserving_checkpoint_dtype(checkpoint, device):
    """Reload stored parameter dtypes after constructors choose their defaults.

    Standard load_state_dict copies FP32 checkpoint values into a BF16 expert
    constructed from the backbone config. Restore exact FP32 values, rather
    than upcasting those already rounded copies.
    """
    config = PreTrainedConfig.from_pretrained(checkpoint)
    config.device = str(device)
    policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config).to(device)
    restored = 0
    with safe_open(Path(checkpoint)/'model.safetensors',framework='pt',device='cpu') as saved:
        for name,param in policy.named_parameters():
            if name not in saved.keys():
                continue
            stored = saved.get_tensor(name)
            if stored.dtype != param.dtype:
                param.data = stored.to(device=param.device)
                restored += param.numel()
    logging.info('Restored checkpoint parameter dtypes for %d elements', restored)
    return policy.eval()


def build_segments(roots):
    old_config = json.loads(subprocess.check_output(['git', 'show', '71c125aa3:project/config/runtime.json']))
    old = np.array([old_config['poses']['stack_hover'][k] for k in JOINTS])
    new = old.copy()
    new[0] = 1
    observe = np.array([old_config['poses']['observe'][k] for k in JOINTS])
    masks = json.loads((roots['clean'] / 'meta/rwfm_learn_segments.json').read_text())['episodes']
    segments, parts, excluded = [], {}, []
    for source, root in roots.items():
        raw = table(root)
        if source == 'clean':
            raw = raw[(raw.episode_index >= 353) & (raw.episode_index < 575)]
        parts[source] = {int(ep): p.sort_values('frame_index') for ep, p in raw.groupby('episode_index')}
        for ep, part in parts[source].items():
            action, state = np.stack(part.action), np.stack(part['observation.state'])
            if source == 'clean':
                cycles = [(COLORS[c['cycle_index']-1], c['mask_start_frame'], c['mask_end_frame']) for c in masks[str(ep)]['cycles']]
            else:
                color = next(c for c, (lo, hi) in TASK2_EPISODE_RANGES.items() if lo <= ep <= hi)
                cycles = [(color, 5, len(part))]
            for color, begin, end in cycles:
                release = release_frame(action, begin, end, observe)
                if release is None:
                    excluded.append(dict(source=source, episode=ep, color=color, reason='no_release'))
                    continue
                poses = [old] if source == 'clean' else [old, new]
                distances = [np.sqrt(((action[begin:release+1, :5]-pose)**2).mean(axis=1)) for pose in poses]
                which = int(np.argmin([d.min() for d in distances]))
                minimum = float(distances[which].min())
                if minimum > .1:
                    excluded.append(dict(source=source, episode=ep, color=color, reason='no_exact_hover', minimum=minimum))
                    continue
                hover = begin + int(np.argmin(distances[which]))
                distance = np.sqrt(((action[hover:release+1, :5]-poses[which])**2).mean(axis=1))
                # Last moment before sustained departure from the taught hover pose.
                departure = next((i for i in range(1, len(distance)-2) if (distance[i:i+3] > .5).all()), None)
                if departure is None:
                    excluded.append(dict(source=source, episode=ep, color=color, reason='no_hover_departure'))
                    continue
                start = hover + departure - 1
                stop = min(release+2, end-1)
                if stop-start < 10:
                    excluded.append(dict(source=source, episode=ep, color=color, reason='short_descent'))
                    continue
                segment_id = f'{source}:{ep}:{color}'
                segments.append(dict(segment_id=segment_id, source=source, episode=ep, color=color,
                                     hover_frame=hover, start_frame=start, release_frame=release, end_frame=stop,
                                     phase_frames=stop-start+1, hover_reference='historical' if which == 0 else 'updated',
                                     hover_exact_rmse=minimum,
                                     start_state_hover_rmse=float(np.sqrt(((state[start, :5]-poses[which])**2).mean())),
                                     start_action_hover_rmse=float(np.sqrt(((action[start, :5]-poses[which])**2).mean())),
                                     reference_pan_change=float(action[release, 0]-action[start, 0]),
                                     reference_roll_change=float(action[release, 4]-action[start, 4])))
    return segments, parts, excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', action='append', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--stride', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--max-contexts', type=int, default=None, help='Explicit benchmark only, not the final evaluation.')
    parser.add_argument('--plan-from', type=Path, default=None, help='Reuse exact contexts and noise seeds from an earlier manifest.')
    parser.add_argument('--clean-episodes', type=int, default=None, help='Fixed seed-based Clean episode subset; all branch episodes retained.')
    args = parser.parse_args()
    if not 1 <= args.stride <= 50:
        parser.error('stride must be 1..50')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', force=True)
    torch.set_num_threads(8)
    clean_id = 'eslab1234/smolvla_rwfm_general_masked575_topgrasp_755ep_v1'
    branch_id = 'eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged'
    roots = {'clean': Path(clean_id), 'branch': resolve_local_path(branch_id)}
    segments, parts, excluded = build_segments(roots)
    selected_clean = None
    if args.clean_episodes is not None:
        available = sorted({s['episode'] for s in segments if s['source'] == 'clean'})
        selected_clean = sorted(np.random.default_rng(args.seed).choice(available, args.clean_episodes, replace=False).tolist())
        segments = [s for s in segments if s['source'] != 'clean' or s['episode'] in selected_clean]
    pd.DataFrame(segments).to_csv(args.output_dir / 'segments.csv', index=False)
    plan = []
    for segment in segments:
        start, stop = segment['start_frame'], segment['end_frame']
        for frame in range(start, stop+1, args.stride):
            plan.append(dict(segment_id=segment['segment_id'], source=segment['source'], episode=segment['episode'],
                             color=segment['color'], frame=frame, index=int(parts[segment['source']][segment['episode']].iloc[frame]['index']),
                             horizon=min(50, stop-frame+1), short_horizon=min(args.stride, stop-frame+1),
                             relative_phase=(frame-start)/max(1, stop-start), release_offset=segment['release_frame']-frame,
                             seed=args.seed+1009*len(plan)))
    if args.plan_from is not None:
        prior = json.loads(args.plan_from.read_text())
        wanted = {(p['segment_id'], p['frame']): p for p in plan}
        reused = [p for p in prior['plan'] if (p['segment_id'], p['frame']) in wanted]
        if len(reused) != len(plan):
            raise ValueError('Earlier evaluation plan does not cover all requested contexts')
        for item in reused:
            expected = wanted[(item['segment_id'], item['frame'])]
            for key in ['index', 'horizon', 'short_horizon', 'release_offset']:
                if item[key] != expected[key]:
                    raise ValueError(f'Plan mismatch in {key}: {item}')
        plan = reused
    if args.max_contexts is not None:
        plan = plan[:args.max_contexts]
    config = vars(args).copy()
    config['output_dir'] = str(args.output_dir)
    config['plan_from'] = str(args.plan_from) if args.plan_from is not None else None
    manifest = dict(config=config, plan=plan, excluded=excluded,
                    scope='Task2 hover-departure through release+2 confirmation frames only; all 127 placement episodes and selected Clean Task2 episodes.',
                    selected_clean_episodes=selected_clean,
                    short_horizon_scope='Nonoverlapping first stride actions cover every selected phase frame once.',
                    uncertainty='One training seed; no held-out or closed-loop evaluation.',
                    spatial_scope='Native joint angles only; Cartesian FK/URDF unavailable; no cm or success-rate claims.')
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    (args.output_dir / 'evaluator.py').write_bytes(Path(__file__).read_bytes())
    logging.info('Segments: %d; contexts/model: %d; excluded: %d', len(segments), len(plan), len(excluded))
    if args.plan_only:
        print(pd.DataFrame(segments).groupby(['source', 'color']).agg(segments=('segment_id', 'size'), frames=('phase_frames', 'sum')).to_string())
        print('EXCLUDED', excluded)
        return
    datasets = {source: LeRobotDataset(identifier, root=roots[source], return_uint8=True)
                for source, identifier in [('clean', clean_id), ('branch', branch_id)]}
    fields = ['model', 'segment_id', 'source', 'episode', 'color', 'frame', 'horizon', 'short_horizon',
              'relative_phase', 'release_offset', 'seed', 'short_arm_sse', 'short_arm_count', 'long_arm_rmse',
              'pan_bias', 'pan_mae', 'pan_max_abs', 'roll_bias', 'roll_mae', 'gripper_mae',
              'short_gripper_abs_sum', 'short_gripper_count', 'early_open_steps', 'closed_reference_steps',
              'missed_open_steps', 'open_reference_steps', 'endpoint_arm_rmse', 'endpoint_pan_bias']
    fields += ['pan_first_bias', 'pan_change_error', 'descent_joints_rmse',
               'release_in_chunk', 'predicted_open_in_chunk', 'release_delay_frames']
    fields += [f'joint_{j}_rmse' for j in range(5)]
    with (args.output_dir / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for spec in args.model:
            label, checkpoint = spec.split('=', 1)
            logging.info('Loading %s', label)
            policy = load_policy_preserving_checkpoint_dtype(checkpoint, args.device)
            manifest.setdefault('loaded_trainable_parameter_dtypes', {})[label] = sorted({str(p.dtype) for p in policy.parameters() if p.requires_grad})
            (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
            processor, postprocessor = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=checkpoint)
            predictions = np.lib.format.open_memmap(args.output_dir / f'{label}_actions.npy', mode='w+', dtype=np.float32,
                                                    shape=(len(plan), 50, 6))
            started = time.monotonic()
            for batch_start in range(0, len(plan), args.batch_size):
                current = plan[batch_start:batch_start+args.batch_size]
                raw = [datasets[p['source']][p['index']] for p in current]
                batch = prepare_torch_batch(raw, processor, torch.device(args.device))
                batch.pop('action', None)
                noise = torch.stack([torch.randn(50, 32, generator=torch.Generator().manual_seed(p['seed'])) for p in current]).to(args.device)
                policy.reset()
                with torch.inference_mode():
                    predicted = postprocessor(policy.predict_action_chunk(batch, noise=noise)).cpu().numpy()
                if not np.isfinite(predicted).all():
                    raise ValueError('Non-finite predictions')
                predictions[batch_start:batch_start+len(current)] = predicted
                for item, action in zip(current, predicted, strict=True):
                    part = parts[item['source']][item['episode']]
                    ref = np.stack(part.action.to_numpy()[item['frame']:item['frame']+item['horizon']])
                    h, short = item['horizon'], item['short_horizon']
                    err = action[:h]-ref
                    before = ref[:short, 5] < 35
                    after = ~before
                    release_inside = 0 <= item['release_offset'] < h
                    open_indices = np.flatnonzero(action[:h, 5] >= 35)
                    row = {k: item[k] for k in fields if k in item}
                    row.update(model=label, short_arm_sse=float((err[:short, :5]**2).sum()), short_arm_count=5*short,
                               long_arm_rmse=float(np.sqrt((err[:, :5]**2).mean())),
                               pan_bias=float(err[:, 0].mean()), pan_mae=float(np.abs(err[:, 0]).mean()),
                               pan_max_abs=float(np.abs(err[:, 0]).max()), roll_bias=float(err[:, 4].mean()),
                               roll_mae=float(np.abs(err[:, 4]).mean()), gripper_mae=float(np.abs(err[:, 5]).mean()),
                               short_gripper_abs_sum=float(np.abs(err[:short, 5]).sum()), short_gripper_count=short,
                               early_open_steps=int((before & (action[:short, 5] >= 35)).sum()), closed_reference_steps=int(before.sum()),
                               missed_open_steps=int((after & (action[:short, 5] < 35)).sum()), open_reference_steps=int(after.sum()),
                               endpoint_arm_rmse=float(np.sqrt((err[-1, :5]**2).mean())), endpoint_pan_bias=float(err[-1, 0]),
                               pan_first_bias=float(err[0, 0]), pan_change_error=float(err[-1, 0]-err[0, 0]),
                               descent_joints_rmse=float(np.sqrt((err[:, 1:4]**2).mean())),
                               release_in_chunk=int(release_inside), predicted_open_in_chunk=int(len(open_indices)>0),
                               release_delay_frames=float(open_indices[0]-item['release_offset']) if release_inside and len(open_indices) else float('nan'))
                    row.update({f'joint_{j}_rmse': float(np.sqrt((err[:, j]**2).mean())) for j in range(5)})
                    writer.writerow(row)
                stream.flush()
                if batch_start % (args.batch_size*10) == 0:
                    count = min(batch_start+args.batch_size, len(plan))
                    logging.info('%s %d/%d; %.1f contexts/s', label, count, len(plan), count/(time.monotonic()-started))
            predictions.flush()
            del predictions, policy, processor, postprocessor, batch, raw, noise, predicted
            gc.collect()
            torch.cuda.empty_cache()
    (args.output_dir / 'COMPLETE').write_text('Task2 hover-to-release action prediction complete; no transport, Task1, optimizer, or robot rollout.\n')


if __name__ == '__main__':
    main()
