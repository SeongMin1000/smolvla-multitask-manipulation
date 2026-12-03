#!/usr/bin/env python3
"""Paired 865/822 full-placement descent gradients and one-step loss probes.

Read-only checkpoints. Shared expert-only FP32 derivatives. Step candidates are
temporary in-memory copies with fresh AdamW state. Probe episodes are disjoint
from that update batch, but all episodes may have been seen during training.
"""
import argparse
import collections
import gc
import hashlib
import json
import logging
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'train'))

from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_gradient_conflict import extract_parameter_groups, prepare_torch_batch, TASK1_EPISODE_RANGES, resolve_local_path
from analyze_smolvla_transport_direction import COLORS, JOINTS, release_frame, table
from evaluate_smolvla_descent import build_segments, load_policy_preserving_checkpoint_dtype
from train_smolvla_same_color_pcgrad import compute_accumulated_task_gradient, compute_pcgrad
from evaluate_smolvla_task1_retention import CLEAN_ID, BRANCH_ID
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors


TASK2_ID = 'eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def task1_descent(action, begin, release, fk, normal, slot_radius_mm=20.):
    """Last departure from the post-grasp height apex; fixed data-only rule.

    Median5 height; choose LAST point within2mm of the global pre-release apex,
    then first sustained3-frame >2mm departure. Require >=10mm total descent and
    >=15 frames. This can include lateral approach and is not a taught hover.
    """
    if release-begin < 15:
        return None, 'short_pre_release', {}
    z = fk.points(action[begin:release+1]) @ normal
    smooth = pd.Series(z).rolling(5, center=True, min_periods=1).median().to_numpy()
    peak = float(smooth.max())
    drop = peak-float(smooth[-1])
    if drop < .010:
        return None, 'less_than10mm_apex_to_release_drop', dict(apex_drop_mm=drop*1000)
    # Last near-apex frame removes the hover dwell before the terminal descent.
    last = int(np.flatnonzero(smooth >= peak-.002)[-1])
    departure = next((i for i in range(last+1, len(smooth)-2)
                      if (smooth[i:i+3] < peak-.002).all()), None)
    if departure is None:
        return None, 'no_sustained_height_departure', {}
    apex_departure = begin+departure-1
    points = fk.points(action[apex_departure:release+1])
    shift = points-points[-1]
    planar_shift = shift-np.outer(shift@normal, normal)
    outside = np.flatnonzero(np.linalg.norm(planar_shift, axis=1) > slot_radius_mm/1000)
    start = apex_departure+(int(outside[-1])+1 if len(outside) else 0)
    if release-start < 14:
        return None, 'short_terminal_descent', dict(apex_drop_mm=drop*1000)
    points = fk.points(action[[start, release]])
    v = points[0]-points[1]
    planar = v-(v@normal)*normal
    if float(v@normal) < .010:
        return None, 'less_than10mm_terminal_slot_descent_or_delayed_opening', dict(
            start_to_release_height_mm=float(v@normal)*1000)
    return start, None, dict(apex_drop_mm=drop*1000, apex_departure_frame=apex_departure,
                            slot_radius_mm=slot_radius_mm, start_to_release_horizontal_mm=float(np.linalg.norm(planar)*1000),
                            start_to_release_height_mm=float(v@normal)*1000)


def build_phases(urdf, slot_radius_mm=20.):
    fk = URDFFK(urdf)
    fk.validate()
    calibration = json.loads(Path('project/config/table_calibration_points.json').read_text())
    xyz = np.array([p['robot_xyz_m'] for p in calibration['points']])
    normal = np.linalg.svd(xyz-xyz.mean(0))[2][-1]
    if normal[2] < 0:
        normal *= -1
    roots = {'clean': Path(CLEAN_ID), 'task1': resolve_local_path(BRANCH_ID), 'task2': resolve_local_path(TASK2_ID)}
    runtime = json.loads(subprocess.check_output(['git', 'show', '71c125aa3:project/config/runtime.json']))
    observe = np.array([runtime['poses']['observe'][k] for k in JOINTS])
    masks = json.loads((roots['clean']/'meta/rwfm_learn_segments.json').read_text())['episodes']
    parts, segments, excluded = {}, [], []
    for source, path in [('clean', roots['clean']), ('branch', roots['task1'])]:
        raw = table(path)
        if source == 'clean':
            raw = raw[raw.episode_index < 353]
        parts[(source, 'Task1')] = {int(ep): p.sort_values('frame_index') for ep, p in raw.groupby('episode_index')}
        for ep, part in parts[(source, 'Task1')].items():
            assert set(part.task_index) == {0}
            a = np.stack(part.action)
            if source == 'clean':
                cycles = [(COLORS[c['cycle_index']-1], c['mask_start_frame'], c['mask_end_frame'], None)
                          for c in masks[str(ep)]['cycles']]
            else:
                color = next(c for c, (lo, hi) in TASK1_EPISODE_RANGES.items() if lo <= ep <= hi)
                held = np.flatnonzero(a[:, 5] <= a[:, 5].min()+1)
                cycles = [(color, 5, len(a), int(held[-1])+1)]
            for color, begin, end, search in cycles:
                row = dict(source=source, task='Task1', episode=ep, color=color, original_phase_start=begin)
                release = release_frame(a, begin if search is None else search, end, observe)
                if release is None:
                    excluded.append(dict(**row, reason='no_reference_opening_ge35'))
                    continue
                start, reason, details = task1_descent(a, begin, release, fk, normal, slot_radius_mm)
                if reason:
                    excluded.append(dict(**row, reason=reason, **details))
                    continue
                segments.append(dict(**row, start_frame=start, release_frame=release,
                                     end_frame=min(release+2, end-1), boundary='FK_height_apex_and_terminal_slot_neighborhood', **details))
    t2, p2, ex2 = build_segments({'clean': roots['clean'], 'branch': roots['task2']})
    for s in t2:
        segments.append(dict(**s, task='Task2', boundary='exact_taught_hover_departure'))
    for s in ex2:
        excluded.append(dict(**s, task='Task2'))
    for source, values in p2.items():
        parts[(source, 'Task2')] = values
    for s in segments:
        s['segment_id'] = f"{s['source']}:{s['task']}:{s['episode']}:{s['color']}"
        s['phase_frames'] = s['end_frame']-s['start_frame']+1
    return roots, parts, segments, excluded, normal


def make_plan(segments, parts, batch_size, probe_size, repeats, seed, sources=('clean', 'branch')):
    pools = collections.defaultdict(list)
    for s in segments:
        pools[(s['source'], s['task'], s['color'])].append(s)
    selected, plan = [], []
    for source in sources:
        source_index = ['clean', 'branch'].index(source)
        for color_index, color in enumerate(COLORS):
            for repeat in range(repeats):
                rng = np.random.default_rng(seed+source_index*100000+color_index*1000+repeat*10)
                chosen = {}
                for task in ['Task1', 'Task2']:
                    pool = sorted(pools[(source, task, color)], key=lambda s: s['episode'])
                    if len(pool) < batch_size+probe_size:
                        raise ValueError(f'{source}/{task}/{color}: {len(pool)} eligible episodes, need {batch_size+probe_size}')
                    order = rng.permutation(len(pool))[:batch_size+probe_size]
                    chosen[task] = [pool[i] for i in order]
                    for s in chosen[task]:
                        if s not in selected:
                            selected.append(s)
                for phase_index, (phase, fraction) in enumerate([('early', .15), ('middle', .5), ('late', .85)]):
                    item = dict(source=source, color=color, repeat=repeat, phase=phase,
                                seed=seed+source_index*1000000+color_index*10000+repeat*100+phase_index)
                    for task in ['Task1', 'Task2']:
                        contexts = []
                        for j, s in enumerate(chosen[task]):
                            # The endpoint is kept at the demo opening; late anchors may have few valid targets.
                            frame = s['start_frame']+int(fraction*(s['release_frame']-s['start_frame']))
                            contexts.append(dict(segment_id=s['segment_id'], episode=s['episode'], color=color,
                                frame=frame, index=int(parts[(source, task)][s['episode']].iloc[frame]['index']),
                                start_frame=s['start_frame'], end_frame=s['end_frame'], release_frame=s['release_frame'],
                                role='update' if j < batch_size else 'probe'))
                        item[task] = contexts
                    plan.append(item)
    return selected, plan


def apply_phase_mask(raw, context):
    """Only score the recorded descent; preserve the original FM trajectory input."""
    idx = torch.arange(50)+context['frame']
    original = raw.get('action_is_pad', torch.zeros(50, dtype=torch.bool))
    pad = original | ((idx < context['start_frame']) | (idx > context['end_frame'])).to(original.device)
    assert int((~pad).sum()) > 0
    return dict(raw, action_is_pad=pad)


def fm_randomness(size, seed, device):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        times = torch.distributions.Beta(1.5, 1.).sample((size,))*.999+.001
        noise = torch.randn(size, 50, 32)
    return noise.to(device), times.to(device)


def loss_value(policy, params, raw, processor, noise, times, microbatch, device):
    count = sum(int((~s['action_is_pad']).sum()) for s in raw)
    total = 0.
    with torch.no_grad():
        for begin in range(0, len(raw), microbatch):
            current = raw[begin:begin+microbatch]
            n = sum(int((~s['action_is_pad']).sum()) for s in current)
            batch = prepare_torch_batch(current, processor, device)
            loss, _ = policy.forward(batch, noise=noise[begin:begin+len(current)], time=times[begin:begin+len(current)])
            total += float(loss)*n/count
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', action='append', required=True)
    parser.add_argument('--urdf', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--probe-size', type=int, default=3)
    parser.add_argument('--microbatch', type=int, default=8)
    parser.add_argument('--slot-radius-mm', type=float, default=20.)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--lr', type=float, default=2e-6)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--sources', nargs='+', choices=['clean', 'branch'], default=['clean', 'branch'])
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', force=True)
    torch.set_num_threads(8)
    roots, parts, segments, excluded, normal = build_phases(args.urdf, args.slot_radius_mm)
    selected, plan = make_plan(segments, parts, args.batch_size, args.probe_size, args.repeats, args.seed, args.sources)
    manifest = dict(config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    dataset_roots={k: str(v) for k, v in roots.items()}, plan=plan,
                    table_plane_normal=normal.tolist(), urdf_sha256=digest(args.urdf), source_sha256=digest(__file__),
                    definitions=dict(Task1=f'After last sustained departure >2mm below median5-smoothed post-grasp FK height apex; >=10mm apex drop AND >=10mm net terminal descent; additionally the remaining command path must stay within{args.slot_radius_mm}mm planar radius of demo release. At least15 pre-release frames.',
                                     Task2='Departure >0.5deg RMS for3 frames from exactly recorded taught hover; historical/updated pose matched per demo.',
                                     end='First >=35 opening for3 frames plus2 confirmation frames, bounded by cycle/episode.',
                                     gradients='6-axis masked FM mean over valid targets inside each descent; shared153 expert/projection tensors in FP32.',
                                     counterfactual=f'Fresh AdamW with betas(.9,.95),eps1e-8,wd1e-10,lr={args.lr:g}; no inherited optimizer moments. Each candidate restored to the same checkpoint before every diagnostic.',
                                     probe='Different episodes from the update batch; not unseen from historical training. Same fixed noise/time before/after and across models.'),
                    limitations=['Task1 boundary inferred with candidate URDF; not an exact taught hover or manually verified full collection.',
                                 'Descent-onset and release are command landmarks, not measured contact or actual block release.',
                                 'Clean and corrected Placement domains are reported separately; 865 may not have trained on corrected R/G/W demos.',
                                 'Frozen checkpoints, one-step adaptation probes, one original training seed; no closed-loop or generalization claim.',
                                 'Paired FM noise matches the existing trainer; conflict can depend on FM noise/time.'])
    pd.DataFrame(segments).to_csv(out/'all_segments.csv', index=False)
    pd.DataFrame(selected).to_csv(out/'selected_segments.csv', index=False)
    pd.DataFrame(excluded).to_csv(out/'excluded_segments.csv', index=False)
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    logging.info('Eligible segments=%d; selected=%d; paired diagnostics/model=%d', len(segments), len(selected), len(plan))
    print(pd.DataFrame(segments).groupby(['source', 'task', 'color']).agg(episodes=('episode', 'size'), frames=('phase_frames', 'median')).to_string(), flush=True)
    if args.plan_only:
        return
    run_inference(args, out, manifest, roots)


def run_inference(args, out, manifest, roots):
    datasets = {
        'clean': LeRobotDataset(CLEAN_ID, root=roots['clean'], delta_timestamps={'action': [i/30 for i in range(50)]}, return_uint8=True),
        'task1': LeRobotDataset(BRANCH_ID, root=roots['task1'], delta_timestamps={'action': [i/30 for i in range(50)]}, return_uint8=True),
        'task2': LeRobotDataset(TASK2_ID, root=roots['task2'], delta_timestamps={'action': [i/30 for i in range(50)]}, return_uint8=True),
    }
    all_rows, expected_names = [], None
    for spec in args.model:
        label, checkpoint = spec.split('=', 1)
        logging.info('Loading %s', label)
        policy = load_policy_preserving_checkpoint_dtype(checkpoint, 'cuda').eval()
        expert = extract_parameter_groups(policy)['expert_all']
        assert len(expert) == 153
        for p in policy.parameters():
            p.requires_grad_(False)
        for p in expert:
            p.requires_grad_(True)
            p.data = p.data.float()
        named = [(name, p) for name, p in policy.named_parameters() if p.requires_grad]
        names, params = [n for n, _ in named], [p for _, p in named]
        assert len(params) == 153 and sum(p.numel() for p in params) == 99849312
        if expected_names is None:
            expected_names = names
        assert names == expected_names
        processor, _ = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=checkpoint)
        originals = [p.detach().clone() for p in params]
        manifest.setdefault('model_audit', {})[label] = dict(weight_sha256=digest(Path(checkpoint)/'model.safetensors'),
            derivative_elements=sum(p.numel() for p in params), derivative_tensors=len(params), dtype='torch.float32',
            derivative_names=names, frozen_backbone=True)
        (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
        started = time.monotonic()
        for i, item in enumerate(manifest['plan']):
            raw, random = {}, {}
            for t, task in enumerate(['Task1', 'Task2']):
                dataset = datasets['clean' if item['source'] == 'clean' else task.lower()]
                for role, size in [('update', args.batch_size), ('probe', args.probe_size)]:
                    contexts = [c for c in item[task] if c['role'] == role]
                    current = []
                    for c in contexts:
                        sample = dataset[c['index']]
                        assert int(sample['episode_index']) == c['episode'] and int(sample['frame_index']) == c['frame']
                        assert ('place each block separately' in sample['task']) == (task == 'Task1')
                        current.append(apply_phase_mask(sample, c))
                    raw[(task, role)] = current
                    # Shared task noise, independent update/probe noise, identical checkpoints.
                    random[(task, role)] = fm_randomness(size, item['seed']+(100000 if role == 'probe' else 0), 'cuda')
                assert not ({c['episode'] for c in item[task] if c['role'] == 'update'} &
                            {c['episode'] for c in item[task] if c['role'] == 'probe'})
            gradients, before = [], {}
            for task in ['Task1', 'Task2']:
                noise, times = random[(task, 'update')]
                g, loss = compute_accumulated_task_gradient(policy, params, raw[(task, 'update')], processor,
                    noise, times, args.microbatch, torch.device('cuda'), valid_frame_accumulation=True)
                gradients.append(g)
                before[(task, 'update')] = loss
                noise, times = random[(task, 'probe')]
                before[(task, 'probe')] = loss_value(policy, params, raw[(task, 'probe')], processor,
                    noise, times, args.microbatch, torch.device('cuda'))
            g1, g2 = gradients
            p1, p2, dot, cosine, conflict = compute_pcgrad(g1, g2)
            candidates = {'OFF': [.5*(a+b) for a, b in zip(g1, g2, strict=True)],
                          'ON': [.5*(a+b) for a, b in zip(p1, p2, strict=True)]}
            row = {k: item[k] for k in ['source', 'color', 'phase', 'repeat', 'seed']}
            row.update(model=label, cosine=cosine, conflict=int(conflict),
                       grad_norm_t1=math.sqrt(sum(float(g.square().sum()) for g in g1)),
                       grad_norm_t2=math.sqrt(sum(float(g.square().sum()) for g in g2)))
            for (task, role), value in before.items():
                row[f'{role}_{task}_before'] = value
            delta_off = None
            for candidate, grads in candidates.items():
                with torch.no_grad():
                    for p, original in zip(params, originals, strict=True):
                        p.copy_(original)
                opt = torch.optim.AdamW(params, lr=args.lr, betas=(.9, .95), eps=1e-8, weight_decay=1e-10)
                for p, g in zip(params, grads, strict=True):
                    p.grad = g
                row[f'{candidate}_preclip_norm'] = float(torch.nn.utils.clip_grad_norm_(params, 10.))
                opt.step()
                opt.zero_grad(set_to_none=True)
                for task in ['Task1', 'Task2']:
                    for role in ['update', 'probe']:
                        noise, times = random[(task, role)]
                        value = loss_value(policy, params, raw[(task, role)], processor, noise, times,
                                           args.microbatch, torch.device('cuda'))
                        row[f'{role}_{task}_after_{candidate}'] = value
                        row[f'{role}_{task}_change_{candidate}'] = value-before[(task, role)]
                if candidate == 'OFF':
                    delta_off = [(p.detach()-original).clone() for p, original in zip(params, originals, strict=True)]
                else:
                    aa = bb = ab = dd = 0.
                    for p, original, off in zip(params, originals, delta_off, strict=True):
                        on = p.detach()-original
                        aa += float(off.square().sum(dtype=torch.float64))
                        bb += float(on.square().sum(dtype=torch.float64))
                        ab += float((off*on).sum(dtype=torch.float64))
                        dd += float((off-on).square().sum(dtype=torch.float64))
                    row['actual_update_angle_deg'] = math.degrees(math.acos(np.clip(ab/max(math.sqrt(aa*bb), 1e-300), -1, 1)))
                    row['actual_update_relative_l2_difference'] = math.sqrt(dd/max(aa, 1e-300))
                del opt
            with torch.no_grad():
                for p, original in zip(params, originals, strict=True):
                    p.copy_(original)
                    assert torch.equal(p, original)
            for role in ['update', 'probe']:
                for task in ['Task1', 'Task2']:
                    row[f'{role}_{task}_ON_minus_OFF'] = row[f'{role}_{task}_after_ON']-row[f'{role}_{task}_after_OFF']
                row[f'{role}_mean_ON_minus_OFF'] = .5*(row[f'{role}_Task1_ON_minus_OFF']+row[f'{role}_Task2_ON_minus_OFF'])
                row[f'{role}_both_tasks_better_ON'] = int(row[f'{role}_Task1_ON_minus_OFF'] < 0 and row[f'{role}_Task2_ON_minus_OFF'] < 0)
                if not conflict:
                    assert row[f'{role}_Task1_ON_minus_OFF'] == row[f'{role}_Task2_ON_minus_OFF'] == 0
            all_rows.append(row)
            pd.DataFrame(all_rows).to_csv(out/'results.csv', index=False)
            logging.info('%s %d/%d %s %s %s repeat%d cosine=%+.3f probe ON-OFF=%+.7f elapsed=%.0fs',
                label, i+1, len(manifest['plan']), item['source'], item['color'], item['phase'], item['repeat'],
                cosine, row['probe_mean_ON_minus_OFF'], time.monotonic()-started)
            del gradients, g1, g2, p1, p2, candidates, delta_off, raw, random
            gc.collect()
        del policy, params, expert, named, processor, originals
        gc.collect()
        torch.cuda.empty_cache()
    summarize(out, pd.DataFrame(all_rows), args.lr)
    (out/'COMPLETE').write_text('Full-phase gradient and fresh-AdamW one-step diagnostics complete. Original model files unchanged.\n')


def summarize(out, data, learning_rate):
    keys = ['model', 'source', 'color']
    metrics = ['cosine', 'conflict', 'actual_update_angle_deg', 'actual_update_relative_l2_difference',
               'probe_mean_ON_minus_OFF', 'update_mean_ON_minus_OFF',
               'probe_Task1_ON_minus_OFF', 'probe_Task2_ON_minus_OFF', 'probe_both_tasks_better_ON']
    data.groupby(keys)[metrics].mean().to_csv(out/'summary_by_color.csv')
    data.groupby(['model', 'source', 'phase'])[metrics].mean().to_csv(out/'summary_by_phase.csv')
    data.groupby(['model', 'source'])[metrics].mean().to_csv(out/'summary_macro.csv')
    data[data.conflict == 1].groupby(['model', 'source'])[metrics].mean().to_csv(out/'summary_conflicts_only.csv')
    checks = dict(models=sorted(data.model.unique().tolist()), diagnostics_per_model=data.groupby('model').size().to_dict(),
                  all_values_finite=bool(np.isfinite(data.select_dtypes(include='number').to_numpy()).all()),
                  common153_expert_tensors_fp32=True, original_parameters_restored_after_every_candidate=True,
                  update_probe_episode_sets_disjoint=True, nonconflicting_candidates_identical=True,
                  optimizer=f'Fresh AdamW at{learning_rate:g}; no historical moments; same candidate starting checkpoint for every probe.',
                  interpretation='ON minus OFF negative means lower masked FM loss on fixed disjoint-probe episodes, not generated-action accuracy or real robot success.',
                  uncertainty='Three batch/noise draws per source/color/phase; diagnostics share episodes and are not independent training replicates. Exploratory, no efficacy significance test.')
    assert checks['all_values_finite']
    (out/'validation.json').write_text(json.dumps(checks, indent=2))
    print(data.groupby(['model', 'source'])[metrics].mean().round(7).to_string())


if __name__ == '__main__':
    main()
