#!/usr/bin/env python3
"""Matched Task1 retention diagnostic on recorded training-domain observations.

Primary: one release-reaching forecast, score last 15 frames before demo opening,
three fixed noise draws. Secondary: nonoverlapping five-action forecasts over the
post-grasp placement phase, one noise draw. Never a closed-loop robot success test.
"""

import argparse
import gc
import hashlib
import json
import logging
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_gradient_conflict import TASK1_EPISODE_RANGES, prepare_torch_batch, resolve_local_path
from analyze_smolvla_transport_direction import COLORS, JOINTS, release_frame, table
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors


CLEAN_ID = 'eslab1234/smolvla_rwfm_general_masked575_topgrasp_755ep_v1'
BRANCH_ID = 'eslab1234/smolvla_task1_hil_575_285k_v4_120ep_trimmed_merged'
METRICS = ['arm_rmse_deg', 'pan_mae_deg', 'planar_rmse_mm', 'planar_peak_mm',
           'position_3d_rmse_mm', 'over10', 'over20', 'gripper_mae',
           'contains_open', 'sustained_open', 'first_open_delay_frames',
           'open_planar_vs_demo_release_mm']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def build_plan(seed, clean_episodes, repeats):
    roots = {'clean': Path(CLEAN_ID), 'branch': resolve_local_path(BRANCH_ID)}
    masks = json.loads((roots['clean'] / 'meta/rwfm_learn_segments.json').read_text())['episodes']
    runtime = json.loads(subprocess.check_output(['git', 'show', '71c125aa3:project/config/runtime.json']))
    observe = np.array([runtime['poses']['observe'][k] for k in JOINTS])
    chosen = sorted(np.random.default_rng(seed).choice(np.arange(353), clean_episodes, replace=False).tolist())
    parts, segments, exclusions = {}, [], []
    for source, root in roots.items():
        raw = table(root)
        raw = raw[raw.episode_index.isin(chosen)] if source == 'clean' else raw
        assert set(raw.task_index) == {0}, 'Task1 only'
        parts[source] = {int(ep): p.sort_values('frame_index') for ep, p in raw.groupby('episode_index')}
        for ep, p in parts[source].items():
            assert np.array_equal(p.frame_index, np.arange(len(p)))
            a = np.stack(p.action)
            assert np.isfinite(a).all() and np.isfinite(np.stack(p['observation.state'])).all()
            if source == 'clean':
                cycles = [(COLORS[c['cycle_index'] - 1], c['mask_start_frame'], c['mask_end_frame'], None)
                          for c in masks[str(ep)]['cycles']]
            else:
                color = next(c for c, (lo, hi) in TASK1_EPISODE_RANGES.items() if lo <= ep <= hi)
                held = np.flatnonzero(a[:, 5] <= a[:, 5].min() + 1.)
                cycles = [(color, 5, len(p), int(held[-1]) + 1)]
            for color, begin, end, search in cycles:
                release = release_frame(a, begin if search is None else search, end, observe)
                stop = min(release + 2, end - 1) if release is not None else end - 1
                segment = dict(segment_id=f'{source}:{ep}:{color}', source=source, episode=ep,
                               color=color, start_frame=begin, end_frame=stop, release_frame=release)
                assert stop >= begin
                segments.append(segment)
                if release is None:
                    exclusions.append(dict(**segment, reason='No qualifying sustained >=35 opening; dense score retained through cycle/episode end'))
    plan = []
    for seg in segments:
        start, stop, release = seg['start_frame'], seg['end_frame'], seg['release_frame']
        for frame in range(start, stop + 1, 5):
            plan.append(dict(segment_id=seg['segment_id'], source=seg['source'], episode=seg['episode'],
                             color=seg['color'], frame=frame, index=int(parts[seg['source']][seg['episode']].iloc[frame]['index']),
                             horizon=min(50, stop - frame + 1), short_horizon=min(5, stop - frame + 1),
                             kind='dense', repeat=0, seed=seed + 1009 * len(plan)))
        if release is None or release - start < 14:
            if release is not None:
                exclusions.append(dict(**seg, reason='Fewer than 15 frames before release; dense score retained'))
            continue
        anchor = max(start, release - 47)
        for repeat in range(repeats):
            plan.append(dict(segment_id=seg['segment_id'], source=seg['source'], episode=seg['episode'],
                             color=seg['color'], frame=anchor, index=int(parts[seg['source']][seg['episode']].iloc[anchor]['index']),
                             horizon=min(50, stop - anchor + 1), short_horizon=0, kind='release_chunk',
                             repeat=repeat, seed=seed + 1009 * len(plan)))
    return roots, chosen, parts, segments, plan, exclusions


def score(pred, ref, fk, projection, start, release_offset=None):
    err = pred - ref
    xyz = (fk.points(pred) - fk.points(ref)) * 1000
    planar = xyz @ projection
    opens = np.flatnonzero(pred[:, 5] >= 35)
    held_open = np.convolve((pred[:, 5] >= 35).astype(int), np.ones(3, int), mode='valid')
    offset = max(0, release_offset - 14) if release_offset is not None else 0
    stop = release_offset + 1 if release_offset is not None else len(ref)
    e, p, x = err[offset:stop], planar[offset:stop], xyz[offset:stop]
    magnitude = np.linalg.norm(p, axis=1)
    first = int(opens[0]) if len(opens) else None
    return dict(arm_rmse_deg=float(np.sqrt((e[:, :5] ** 2).mean())),
                pan_mae_deg=float(np.abs(e[:, 0]).mean()),
                planar_rmse_mm=float(np.sqrt((p * p).sum(1).mean())),
                planar_peak_mm=float(magnitude.max()),
                position_3d_rmse_mm=float(np.sqrt((x * x).sum(1).mean())),
                over10=int(magnitude.max() >= 10), over20=int(magnitude.max() >= 20),
                gripper_mae=float(np.abs(e[:, 5]).mean()), contains_open=int(first is not None),
                sustained_open=int((held_open >= 3).any()),
                first_open_delay_frames=first - release_offset if first is not None and release_offset is not None else np.nan,
                open_planar_vs_demo_release_mm=float(np.linalg.norm((fk.points(pred[first]) - fk.points(ref[release_offset])) @ projection) * 1000)
                if first is not None and release_offset is not None else np.nan,
                scored_frames=stop - offset, start_frame=start)


def summarize(out, segments, plan, parts, labels, fk, projection):
    groups = {}
    for i, item in enumerate(plan):
        groups.setdefault(item['segment_id'], []).append(i)
    rows = []
    for label in labels:
        forecasts = np.load(out / f'{label}_actions.npy', mmap_mode='r')
        assert forecasts.shape == (len(plan), 50, 6) and np.isfinite(forecasts).all()
        for seg in segments:
            a = np.stack(parts[seg['source']][seg['episode']].action)
            begin, end = seg['start_frame'], seg['end_frame']
            dense = np.full((end - begin + 1, 6), np.nan)
            coverage = np.zeros(len(dense), int)
            for i in groups[seg['segment_id']]:
                item = plan[i]
                if item['kind'] == 'dense':
                    off, n = item['frame'] - begin, item['short_horizon']
                    dense[off:off+n] = forecasts[i, :n]
                    coverage[off:off+n] += 1
                else:
                    frame, h = item['frame'], item['horizon']
                    rows.append(dict(model=label, source=seg['source'], episode=seg['episode'], color=seg['color'],
                                     segment_id=seg['segment_id'], scope='release_chunk', repeat=item['repeat'],
                                     **score(forecasts[i, :h], a[frame:frame+h], fk, projection, frame,
                                             seg['release_frame'] - frame)))
            assert (coverage == 1).all() and np.isfinite(dense).all()
            rows.append(dict(model=label, source=seg['source'], episode=seg['episode'], color=seg['color'],
                             segment_id=seg['segment_id'], scope='dense_postgrasp', repeat=0,
                             **score(dense, a[begin:end+1], fk, projection, begin)))
    scores = pd.DataFrame(rows)
    scores.to_csv(out / 'forecast_scores.csv', index=False)
    keys = ['model', 'source', 'scope', 'episode', 'color', 'segment_id']
    averaged = scores.groupby(keys, as_index=False)[METRICS].mean()
    averaged.to_csv(out / 'segment_scores.csv', index=False)
    summary = averaged.groupby(['model', 'source', 'scope', 'color'], as_index=False)[METRICS].mean()
    summary = summary.merge(averaged.groupby(['model', 'source', 'scope', 'color']).size().rename('segments'),
                            on=['model', 'source', 'scope', 'color'])
    summary.to_csv(out / 'summary_by_color.csv', index=False)
    summary.groupby(['model', 'source', 'scope'])[METRICS].mean().to_csv(out / 'summary_color_macro.csv')
    rng = np.random.default_rng(20261016)
    paired = []
    for left, right in [('FP32_ON', 'FP32_OFF'), ('FP32_ON', '822'), ('FP32_OFF', '822')]:
        if left not in labels or right not in labels:
            continue
        both = averaged[averaged.model == left].merge(averaged[averaged.model == right],
            on=['source', 'scope', 'episode', 'color', 'segment_id'], suffixes=('_left', '_right'), validate='one_to_one')
        for (source, scope), group in both.groupby(['source', 'scope']):
            for metric in METRICS:
                d = group[['episode', 'color']].copy()
                d['delta'] = group[metric + '_left'] - group[metric + '_right']
                d = d.dropna()
                if d.empty:
                    continue
                for color in COLORS + ['ALL_COLOR_MACRO']:
                    sub = d if color == 'ALL_COLOR_MACRO' else d[d.color == color]
                    if sub.empty:
                        continue
                    if color == 'ALL_COLOR_MACRO' and source == 'clean':
                        matrix = sub.pivot(index='episode', columns='color', values='delta').reindex(columns=COLORS).to_numpy()
                        sampled = matrix[rng.integers(len(matrix), size=(5000, len(matrix)))]
                        boot = np.nanmean(np.nanmean(sampled, axis=1), axis=1)
                        mean = np.nanmean(np.nanmean(matrix, axis=0))
                    elif color == 'ALL_COLOR_MACRO' and source == 'branch':
                        # Stratify by color, to retain equal-color rather than episode-frequency weights.
                        boot = np.mean([rng.choice(v.delta.to_numpy(), (5000, len(v)), replace=True).mean(1)
                                        for _, v in sub.groupby('color')], axis=0)
                        mean = sub.groupby('color').delta.mean().mean()
                    else:
                        # Clean's five colors share a physical episode: resample episodes, not frames/noise draws.
                        values = sub.groupby('episode').delta.mean().to_numpy()
                        boot = rng.choice(values, (5000, len(values)), replace=True).mean(1)
                        mean = values.mean()
                    paired.append(dict(left=left, right=right, source=source, scope=scope, color=color,
                                       metric=metric, physical_episodes=sub.episode.nunique(), delta=mean,
                                       ci_low=np.quantile(boot, .025), ci_high=np.quantile(boot, .975)))
    pd.DataFrame(paired).to_csv(out / 'paired_comparisons.csv', index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for col, source in enumerate(['clean', 'branch']):
        for row, metric in enumerate(['planar_rmse_mm', 'contains_open']):
            ax = axes[row, col]
            for j, label in enumerate(labels):
                d = summary[(summary.source == source) & (summary.scope == 'release_chunk') & (summary.model == label)].set_index('color').reindex(COLORS)
                ax.bar(np.arange(5) + (j-(len(labels)-1)/2)*.24, d[metric], width=.23, label=label)
            ax.set_xticks(np.arange(5), COLORS)
            ax.set_title(source + ': ' + ('last-0.5s planar RMSE (URDF mm)' if row == 0 else 'chunk contains opening command (fraction)'))
            ax.grid(axis='y', alpha=.2)
            ax.legend()
    fig.suptitle('Task1 retention: recorded observations; three noise draws; not robot success')
    fig.savefig(out / 'task1_retention.png', dpi=160)
    fig.savefig(out / 'task1_retention.pdf')
    plt.close(fig)
    return dict(all_predictions_finite=True, dense_phase_frames_scored_exactly_once=True,
                contexts_per_model=len(plan), segments_per_model=len(segments),
                release_segments_per_model=int((averaged[averaged.model == labels[0]].scope == 'release_chunk').sum()),
                primary_noise_repeats=int(scores[scores.scope == 'release_chunk'].repeat.nunique()),
                bootstrap='5000 paired physical-episode draws; average noise draws first; branch macro stratified by color; exploratory intervals, no multiplicity correction')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', action='append', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--urdf', type=Path, required=True)
    parser.add_argument('--clean-episodes', type=int, default=20)
    parser.add_argument('--noise-repeats', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--score-only', action='store_true')
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=args.score_only)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', force=True)
    torch.set_num_threads(8)
    roots, chosen, parts, segments, plan, exclusions = build_plan(args.seed, args.clean_episodes, args.noise_repeats)
    fk = URDFFK(args.urdf)
    validation = fk.validate()
    calibration = json.loads(Path('project/config/table_calibration_points.json').read_text())
    xyz = np.array([p['robot_xyz_m'] for p in calibration['points']])
    normal = np.linalg.svd(xyz - xyz.mean(0))[2][-1]
    if normal[2] < 0:
        normal *= -1
    projection = np.eye(3) - np.outer(normal, normal)
    # Independent score invariants: exact commands have zero error; opening is a command threshold only.
    q = np.zeros((20, 6)); q[17:, 5] = 40
    check = score(q, q, fk, projection, 0, 17)
    assert check['planar_rmse_mm'] == check['arm_rmse_deg'] == 0 and check['sustained_open'] == 1
    manifest = dict(config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    selected_clean_episodes=chosen, dataset_roots={k: str(v) for k, v in roots.items()},
                    segments=segments, plan=plan, exclusions=exclusions, table_plane_normal=normal.tolist(),
                    urdf_sha256=sha(args.urdf), source_sha256=sha(__file__),
                    task='Task1 only, original dataset language prompts; all branch120 and fixed Clean20 physical episodes',
                    primary='One forecast anchored min(47 frames before GT opening, phase start); score final15 frames through GT opening; three noise draws averaged within segment.',
                    secondary='Every5-frame refreshed recorded observation; score first5 predicted actions once over post-grasp movement to opening+2 confirmation frames, or cycle/episode end if no qualifying opening.',
                    release_detection='>=35 gripper command for3 frames, away from observe pose; branch search after last within1 of episode minimum grip.',
                    limitations=['Training-domain observations; no unseen-generalization or physical-success claim.',
                                 'URDF gripper frame, not measured block center/contact; historical robot URDF identity remains unverified.',
                                 'No predicted action is propagated to a subsequent recorded observation.',
                                 'One training seed; noise repeats are not independent robot trials.',
                                 'Missing opening is censored by a finite forecast; conditional opening-position subsets may differ.',
                                 'Fixed >=35 opening threshold excludes some lower-amplitude releases from primary scores; all such segments remain in dense scores.'])
    if not args.score_only:
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        pd.DataFrame(segments).to_csv(out / 'segments.csv', index=False)
        for name in [Path(__file__).name, 'evaluate_smolvla_descent.py', 'analyze_smolvla_descent_slot_direction.py', 'analyze_smolvla_transport_direction.py', 'analyze_smolvla_gradient_conflict.py']:
            (out / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    else:
        saved = json.loads((out / 'manifest.json').read_text())
        assert saved['plan'] == plan and saved['segments'] == segments
        manifest = saved
    logging.info('Segments=%d; contexts/model=%d; exclusions=%s', len(segments), len(plan), exclusions)
    if args.plan_only:
        print(pd.DataFrame(segments).groupby(['source', 'color']).agg(segments=('episode', 'size'), releases=('release_frame', 'count')).to_string())
        return
    if not args.score_only:
        datasets = {s: LeRobotDataset(CLEAN_ID if s == 'clean' else BRANCH_ID, root=r, return_uint8=True)
                    for s, r in roots.items()}
        for spec in args.model:
            label, checkpoint = spec.split('=', 1)
            logging.info('Loading %s', label)
            policy = load_policy_preserving_checkpoint_dtype(checkpoint, args.device)
            manifest.setdefault('parameter_dtypes', {})[label] = sorted({str(p.dtype) for p in policy.parameters() if p.requires_grad})
            manifest.setdefault('checkpoint_weight_sha256', {})[label] = sha(Path(checkpoint) / 'model.safetensors')
            processor, postprocessor = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=checkpoint)
            predictions = np.lib.format.open_memmap(out / f'{label}_actions.npy', mode='w+', dtype=np.float32, shape=(len(plan), 50, 6))
            started = time.monotonic()
            for begin in range(0, len(plan), args.batch_size):
                current = plan[begin:begin+args.batch_size]
                raw = [datasets[p['source']][p['index']] for p in current]
                assert all('place each block separately' in item['task'] for item in raw)
                batch = prepare_torch_batch(raw, processor, torch.device(args.device))
                batch.pop('action', None)
                noise = torch.stack([torch.randn(50, 32, generator=torch.Generator().manual_seed(p['seed'])) for p in current]).to(args.device)
                policy.reset()
                with torch.inference_mode():
                    predicted = postprocessor(policy.predict_action_chunk(batch, noise=noise)).cpu().numpy()
                assert np.isfinite(predicted).all()
                predictions[begin:begin+len(current)] = predicted
                if begin % (args.batch_size * 10) == 0:
                    done = begin + len(current)
                    logging.info('%s %d/%d (%.1f contexts/s)', label, done, len(plan), done / (time.monotonic() - started))
            predictions.flush()
            (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
            del predictions, policy, processor, postprocessor, batch, raw, noise, predicted
            gc.collect()
            torch.cuda.empty_cache()
    labels = [s.split('=', 1)[0] for s in args.model]
    validation.update(summarize(out, segments, plan, parts, labels, fk, projection))
    validation.update(task1_only=True, held_out=False, closed_loop=False,
                      score_invariants_passed=True, limitations=manifest['limitations'])
    (out / 'validation.json').write_text(json.dumps(validation, indent=2))
    (out / 'COMPLETE').write_text('Task1 retention inference and summaries complete; not robot success.\n')
    print(pd.read_csv(out / 'summary_color_macro.csv', dtype={'model': str}).to_string(index=False))


if __name__ == '__main__':
    main()
