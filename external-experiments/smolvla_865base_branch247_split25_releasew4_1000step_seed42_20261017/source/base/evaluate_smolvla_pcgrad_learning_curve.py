#!/usr/bin/env python3
"""Matched checkpoint learning curves on the existing recorded-observation cohorts.

Reuses the exact release-reaching contexts/noise of the previous Task1 retention
and Task2 evaluations. This is an exploratory training-domain diagnostic, never
a physical rollout or an unseen-data sample-efficiency benchmark.
"""

import argparse
import gc
import json
import logging
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_gradient_conflict import prepare_torch_batch, resolve_local_path
from analyze_smolvla_transport_direction import COLORS, table
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from evaluate_smolvla_task1_retention import BRANCH_ID, CLEAN_ID, score, sha
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors


STEPS = [2500, 5000, 7500, 10000, 12500, 15000]
METRICS = ['planar_rmse_mm', 'arm_rmse_deg', 'signed_toward_slot_mm',
           'along_slot_mae_mm', 'gripper_mae', 'contains_open', 'sustained_open']


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def audit_training(root):
    configs = {arm: json.loads((root / arm / 'actual_training_args.json').read_text())
               for arm in ['ON', 'OFF']}
    allowed = {'job_name', 'output_dir', 'use_pcgrad'}
    differences = {k: [configs['ON'].get(k), configs['OFF'].get(k)]
                   for k in configs['ON'] | configs['OFF']
                   if configs['ON'].get(k) != configs['OFF'].get(k)}
    assert set(differences) == allowed
    assert configs['ON']['use_pcgrad'] and not configs['OFF']['use_pcgrad']
    historical = yaml.safe_load((root / 'historical_on_config.yaml').read_text())
    historical = {k: v['value'] for k, v in historical.items() if k != '_wandb'}
    keys = ['microbatch_per_task', 'micro_batch_size', 'steps', 'seed', 'lr',
            'final_lr', 'warmup_steps', 'task1_dataset', 'task2_dataset', 'paired_fm_randomness']
    for k in keys:
        old = float(historical[k]) if k in ['lr', 'final_lr'] else historical[k]
        assert configs['ON'][k] == old, (k, configs['ON'][k], old)
    base = Path(configs['ON']['policy_path'])
    base_config = json.loads((base / 'train_config.json').read_text())
    parent_id = base_config['policy']['pretrained_path']
    parent = Path(parent_id)
    if not parent.is_dir():
        snapshots = Path.home() / '.cache/huggingface/hub' / ('models--' + parent_id.replace('/', '--')) / 'snapshots'
        candidates = sorted(snapshots.glob('*/train_config.json'))
        assert len(candidates) == 1, candidates
        parent = candidates[0].parent
    parent_config = json.loads((parent / 'train_config.json').read_text())
    result = dict(on_off_differences=differences,
                  task1_samples_per_update=configs['ON']['microbatch_per_task'],
                  task2_samples_per_update=configs['ON']['microbatch_per_task'],
                  total_samples_per_update=2 * configs['ON']['microbatch_per_task'],
                  physical_microbatch=configs['ON']['micro_batch_size'],
                  historical_initial_pcgrad_same_batch_and_schedule=True,
                  base822_batch_size=base_config['batch_size'],
                  parent865_batch_size=parent_config['batch_size'],
                  note='Microbatch8 is accumulated to16 per task,32 per update. Base822 has a different dataset/sampler;865 was fullFT. Neither is a matched ON/OFF control.')
    logs = {a: pd.read_csv(root / a / 'training_metrics.csv') for a in configs}
    assert len(logs['ON']) == len(logs['OFF']) == 15000
    assert np.array_equal(logs['ON'].color, logs['OFF'].color)
    assert np.array_equal(logs['ON'].lr, logs['OFF'].lr)
    return configs, result, logs


def build_reused_plan(root):
    t1dir, t2dir = root / 'task1_retention_v1_20261016', root / 'evaluation'
    t1 = json.loads((t1dir / 'manifest.json').read_text())
    t2 = json.loads((t2dir / 'manifest.json').read_text())
    segments = {('T1', s['segment_id']): s for s in t1['segments']}
    segments.update({('T2', s['segment_id']): s for s in pd.read_csv(t2dir / 'segments.csv').to_dict('records')})
    plan = []
    for i, item in enumerate(t1['plan']):
        if item['kind'] == 'release_chunk':
            plan.append(dict(item, task='T1', origin_index=i))
    seen = set()
    for i, item in enumerate(t2['plan']):
        if item['segment_id'] not in seen and 0 <= item['release_offset'] < item['horizon']:
            plan.append(dict(item, task='T2', repeat=0, origin_index=i))
            seen.add(item['segment_id'])
    assert len(seen) == 227
    assert sum(p['task'] == 'T1' for p in plan) == 642
    roots = {('T1', 'clean'): Path(CLEAN_ID), ('T2', 'clean'): Path(CLEAN_ID),
             ('T1', 'branch'): resolve_local_path(BRANCH_ID),
             ('T2', 'branch'): resolve_local_path('eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged')}
    identifiers = {('T1', 'clean'): CLEAN_ID, ('T2', 'clean'): CLEAN_ID,
                   ('T1', 'branch'): BRANCH_ID,
                   ('T2', 'branch'): 'eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged'}
    parts = {}
    for key, path in roots.items():
        selected = {p['episode'] for p in plan if (p['task'], p['source']) == key}
        raw = table(path)
        raw = raw[raw.episode_index.isin(selected)]
        tasks = pd.read_parquet(path / 'meta/tasks.parquet').reset_index()
        expected_text = 'place each block separately' if key[0] == 'T1' else 'stack each block'
        matching_ids = set(tasks.loc[tasks.task.str.contains(expected_text, regex=False), 'task_index'])
        assert set(raw.task_index) == matching_ids, (key, set(raw.task_index), matching_ids)
        parts[key] = {int(ep): v.sort_values('frame_index') for ep, v in raw.groupby('episode_index')}
    for p in plan:
        seg = segments[p['task'], p['segment_id']]
        p['release_offset'] = int(seg['release_frame']) - p['frame']
        assert p['release_offset'] >= 14 and p['release_offset'] < p['horizon']
        part = parts[p['task'], p['source']][p['episode']]
        assert int(part.iloc[p['frame']]['index']) == p['index']
    return plan, roots, identifiers, parts, (t1dir, t2dir)


def get_scores(predictions, plan, parts, fk, projection, slots, arm, step):
    rows = []
    for pred, p in zip(predictions, plan, strict=True):
        h, frame, offset = p['horizon'], p['frame'], p['release_offset']
        ref = np.stack(parts[p['task'], p['source']][p['episode']].action.iloc[frame:frame+h])
        metrics = score(pred[:h], ref, fk, projection, frame, offset)
        metrics.update(signed_toward_slot_mm=np.nan, along_slot_mae_mm=np.nan)
        if p['task'] == 'T2':
            axis = projection @ (slots[p['source'], p['color']] - fk.points(ref[offset]))
            if np.linalg.norm(axis) > .005:
                axis /= np.linalg.norm(axis)
                near = ((fk.points(pred[:h]) - fk.points(ref)) @ projection * 1000)[offset-14:offset+1]
                along = near @ axis
                metrics.update(signed_toward_slot_mm=float(along.mean()), along_slot_mae_mm=float(np.abs(along).mean()))
        rows.append(dict(arm=arm, step=step, samples_seen=step*32, task=p['task'],
                         source=p['source'], segment_id=p['segment_id'], episode=p['episode'],
                         color=p['color'], repeat=p['repeat'], **metrics))
    return pd.DataFrame(rows)


def summarize(out, frame, logs):
    keys = ['arm', 'step', 'samples_seen', 'task', 'source', 'segment_id', 'episode', 'color']
    segments = frame.groupby(keys, as_index=False)[METRICS].mean()
    segments.to_csv(out / 'segment_scores.csv', index=False)
    bycolor = segments.groupby(['arm', 'step', 'samples_seen', 'task', 'source', 'color'], as_index=False)[METRICS].mean()
    bycolor.to_csv(out / 'summary_by_color.csv', index=False)
    macro = bycolor.groupby(['arm', 'step', 'samples_seen', 'task', 'source'], as_index=False)[METRICS].mean()
    macro.to_csv(out / 'summary_color_macro.csv', index=False)
    rng = np.random.default_rng(20261016)
    paired = []
    for (step, task, source), group in segments.groupby(['step', 'task', 'source']):
        if step == 0:
            continue
        both = group[group.arm == 'ON'].merge(group[group.arm == 'OFF'],
                on=['episode', 'color', 'segment_id'], suffixes=('_on', '_off'), validate='one_to_one')
        for metric in METRICS:
            d = both[['episode', 'color']].copy()
            d['delta'] = both[metric+'_on'] - both[metric+'_off']
            d = d.dropna()
            if d.empty:
                continue
            if source == 'clean':
                matrix = d.pivot(index='episode', columns='color', values='delta').reindex(columns=COLORS).to_numpy()
                sampled = matrix[rng.integers(len(matrix), size=(5000, len(matrix)))]
                boot = np.nanmean(np.nanmean(sampled, axis=1), axis=1)
                mean = np.nanmean(np.nanmean(matrix, axis=0))
            else:
                boot = np.mean([rng.choice(v.delta.to_numpy(), (5000, len(v)), replace=True).mean(1)
                                for _, v in d.groupby('color')], axis=0)
                mean = d.groupby('color').delta.mean().mean()
            paired.append(dict(step=step, task=task, source=source, metric=metric,
                               on_minus_off=float(mean), ci_low=float(np.quantile(boot, .025)),
                               ci_high=float(np.quantile(boot, .975))))
    pd.DataFrame(paired).to_csv(out / 'paired_comparisons.csv', index=False)
    auc_rows, threshold_rows = [], []
    for (task, source), group in macro.groupby(['task', 'source']):
        baseline = group[group.step == 0].iloc[0]
        for metric in ['planar_rmse_mm', 'arm_rmse_deg', 'along_slot_mae_mm']:
            if not np.isfinite(baseline[metric]):
                continue
            curves = {}
            for arm in ['ON', 'OFF']:
                curve = pd.concat([group[group.step == 0], group[group.arm == arm]]).sort_values('step')
                curves[arm] = curve
                auc = np.trapz(curve[metric], curve.step) / 15000
                auc_rows.append(dict(task=task, source=source, metric=metric, arm=arm,
                                     step_normalized_auc=float(auc), lower_is_better=True))
                for improvement in [.1, .2, .3]:
                    target = baseline[metric] * (1-improvement)
                    reached = curve[curve[metric] <= target]
                    threshold_rows.append(dict(task=task, source=source, metric=metric, arm=arm,
                        relative_improvement=improvement, target=float(target),
                        first_saved_step=int(reached.step.iloc[0]) if len(reached) else None,
                        note='Saved-checkpoint grid only; no interpolation; in-sample command error, not robot success.'))
    pd.DataFrame(auc_rows).to_csv(out / 'curve_auc.csv', index=False)
    pd.DataFrame(threshold_rows).to_csv(out / 'threshold_crossings.csv', index=False)
    bins = []
    for arm, log in logs.items():
        for stop in STEPS:
            part = log[(log.step > stop-2500) & (log.step <= stop)]
            bins.append(dict(arm=arm, stop=stop, mean_loss_t1=part.loss_t1.mean(),
                             mean_loss_t2=part.loss_t2.mean(), mean_loss_total=part.loss_total.mean(),
                             projection_fraction=part.projection_applied.mean(),
                             logged_compute_seconds_cumulative=log[log.step <= stop].step_time_s.sum()))
    pd.DataFrame(bins).to_csv(out / 'training_loss_bins.csv', index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric, name, ylabel in [('planar_rmse_mm', 'learning_curves', 'Last-0.5s planar RMSE (URDF mm)'),
                               ('along_slot_mae_mm', 'slot_axis_curves', 'Last-0.5s absolute slot-axis error (URDF mm)')]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
        for row, task in enumerate(['T1', 'T2']):
            for col, source in enumerate(['branch', 'clean']):
                ax = axes[row, col]
                sub = macro[(macro.task == task) & (macro.source == source)]
                for arm, color in [('ON', '#2563eb'), ('OFF', '#e76f00')]:
                    d = pd.concat([sub[sub.step == 0], sub[sub.arm == arm]]).sort_values('step')
                    if d[metric].notna().any():
                        ax.plot(d.step, d[metric], marker='o', color=color, label=arm)
                ax.set_title(f'{task}: {source}'); ax.set_xlabel('Additional training steps (32 samples/update)')
                ax.set_ylabel(ylabel); ax.grid(alpha=.25)
                if ax.lines:
                    ax.legend()
        fig.suptitle('Matched PCGrad ON/OFF: recorded training-domain observations; exploratory')
        fig.savefig(out / f'{name}.png', dpi=160); fig.savefig(out / f'{name}.pdf'); plt.close(fig)
    return macro


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', force=True)
    torch.set_num_threads(8)
    root, out = args.experiment.resolve(), args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=args.resume)
    file_handler = logging.FileHandler(out / 'run.log')
    file_handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    logging.getLogger().addHandler(file_handler)
    configs, audit, logs = audit_training(root)
    write_json(out / 'batch_and_training_audit.json', audit)
    plan, roots, identifiers, parts, prior_dirs = build_reused_plan(root)
    direction = root / 'direction_evaluation'
    geometry = json.loads((direction / 'validation.json').read_text())
    fk = URDFFK(geometry['urdf']); validation = fk.validate()
    assert sha(geometry['urdf']) == geometry['urdf_sha256']
    normal = np.array(geometry['table_plane_normal'])
    plane = np.eye(3) - np.outer(normal, normal)
    slots_frame = pd.read_csv(direction / 'task1_slot_references.csv')
    slots = {(r.source, r.color): np.array([r.x_m, r.y_m, r.z_m])
             for r in slots_frame.itertuples() if r.tcp_local_z_offset_m == 0}
    manifest = dict(plan=plan, contexts_per_model=len(plan), inference_batch_size=args.batch_size,
        steps=STEPS, training_audit=audit, source_sha256=sha(__file__),
        reused_manifests=[dict(path=str(p / 'manifest.json'), sha256=sha(p / 'manifest.json')) for p in prior_dirs],
        scoring='Exact prior release-reaching anchors/noise; last15 frames through demo opening; Task1 three noises averaged, Task2 one; equal five-color weights.',
        selected_metrics=METRICS, threshold_relative_improvements=[.1, .2, .3],
        limitations=['Exploratory question posed after final-checkpoint results were seen.',
                     'Training-domain episodes, one training seed, no closed-loop execution or unseen-generalization claim.',
                     'URDF command positions; block/contact/motor dynamics not simulated; historical calibration identity unverified.',
                     'Task1 release landmark uses sustained command>=35, is not universal contact ground truth, and excludes six unqualified segments.',
                     'Noise draws are not independent physical trials; bootstrap intervals exclude training/calibration uncertainty.',
                     'Pointwise exploratory intervals are not multiplicity-adjusted; inspect all checkpoints, tasks and cohorts.',
                     'Logged step time is descriptive; sequential runs do not establish end-to-end wall-clock speedup.'])
    if (out / 'manifest.json').exists():
        previous = json.loads((out / 'manifest.json').read_text())
        assert previous['plan'] == plan
    write_json(out / 'manifest.json', manifest)
    (out / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    if args.plan_only:
        print(json.dumps(audit, indent=2)); print(pd.DataFrame(plan).groupby(['task', 'source']).size()); return
    # Cache each unique recorded observation once. Never modify any checkpoint.
    raw_cache = {}
    datasets = {}
    rows = []
    identities = {}
    for step, arm in [(0, 'BASE')] + [(s, a) for s in STEPS for a in ['ON', 'OFF']]:
        label = f'{arm}_{step:06d}'
        path = Path(configs['ON']['policy_path']) if step == 0 else root / arm / 'checkpoints' / f'{step:06d}' / 'pretrained_model'
        identities[label] = dict(path=str(path), sha256=sha(path / 'model.safetensors'))
        write_json(out / 'checkpoint_identities.json', identities)
        dest = out / f'{label}_actions.npy'
        reused = step in [0, 15000]
        if dest.exists() and args.resume:
            predictions = np.load(dest)
            assert predictions.shape == (len(plan), 50, 6) and np.isfinite(predictions).all()
        elif reused:
            old_label = '822' if step == 0 else f'FP32_{arm}'
            arrays = [np.load(d / f'{old_label}_actions.npy', mmap_mode='r') for d in prior_dirs]
            predictions = np.stack([arrays[0 if p['task'] == 'T1' else 1][p['origin_index']] for p in plan])
            np.save(dest, predictions)
        else:
            if not raw_cache:
                logging.info('Caching unique recorded observations')
                for key, path_root in roots.items():
                    datasets[key] = LeRobotDataset(identifiers[key], root=path_root, return_uint8=True)
                for p in plan:
                    key = (p['task'], p['source'], p['index'])
                    if key not in raw_cache:
                        raw = datasets[key[:2]][p['index']]
                        expected = 'place each block separately' if p['task'] == 'T1' else 'stack'
                        assert expected in raw['task'].lower(), (key, raw['task'])
                        raw_cache[key] = raw
                logging.info('Cached %d observations', len(raw_cache))
            logging.info('Loading %s', label)
            policy = load_policy_preserving_checkpoint_dtype(path, args.device)
            processor, postprocessor = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=path)
            predictions = np.empty((len(plan), 50, 6), dtype=np.float32)
            started = time.monotonic()
            for begin in range(0, len(plan), args.batch_size):
                current = plan[begin:begin+args.batch_size]
                raw = [raw_cache[p['task'], p['source'], p['index']] for p in current]
                batch = prepare_torch_batch(raw, processor, torch.device(args.device)); batch.pop('action', None)
                noise = torch.stack([torch.randn(50, 32, generator=torch.Generator().manual_seed(p['seed']))
                                     for p in current]).to(args.device)
                policy.reset()
                with torch.inference_mode():
                    pred = postprocessor(policy.predict_action_chunk(batch, noise=noise)).cpu().numpy()
                assert np.isfinite(pred).all()
                predictions[begin:begin+len(current)] = pred
                if begin % (args.batch_size*5) == 0:
                    logging.info('%s %d/%d (%.1f contexts/s)', label, begin+len(current), len(plan),
                                 (begin+len(current))/(time.monotonic()-started))
            np.save(dest, predictions)
            del policy, processor, postprocessor, batch, noise, pred, raw
            gc.collect(); torch.cuda.empty_cache()
        scores = get_scores(predictions, plan, parts, fk, plane, slots, arm, step)
        rows.append(scores)
        scores.to_csv(out / f'{label}_scores.csv', index=False)
        write_json(out / 'status.json', dict(completed=label, updated_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                                            inferred=not reused, contexts=len(plan)))
        logging.info('Scored %s, reused_previous_predictions=%s', label, reused)
    frame = pd.concat(rows, ignore_index=True)
    frame.to_csv(out / 'forecast_scores.csv', index=False)
    # Independent agreement with published endpoint tables, before interpreting curves.
    t1_prior = pd.read_csv(prior_dirs[0] / 'summary_color_macro.csv', dtype={'model': str})
    t2_prior = pd.read_csv(direction / 'single_chunk_comparison/summary_color_macro.csv', dtype={'model': str})
    macro = summarize(out, frame, logs)
    checks = []
    for step, arm, old in [(0, 'BASE', '822'), (15000, 'ON', 'FP32_ON'), (15000, 'OFF', 'FP32_OFF')]:
        for source in ['clean', 'branch']:
            actual = macro[(macro.step == step) & (macro.arm == arm) & (macro.task == 'T1') & (macro.source == source)].iloc[0]
            prior = t1_prior[(t1_prior.model == old) & (t1_prior.source == source) & (t1_prior.scope == 'release_chunk')].iloc[0]
            checks.append(abs(actual.planar_rmse_mm-prior.planar_rmse_mm))
        actual = macro[(macro.step == step) & (macro.arm == arm) & (macro.task == 'T2') & (macro.source == 'branch')].iloc[0]
        prior = t2_prior[t2_prior.model == old].iloc[0]
        checks.extend([abs(actual.planar_rmse_mm-prior.planar_rmse_mm),
                       abs(actual.signed_toward_slot_mm-prior.signed_toward_slot_mm)])
    assert max(checks) < 1e-9, checks
    # Re-read the weight hashes to ensure evaluations did not mutate checkpoint files.
    assert all(sha(Path(v['path']) / 'model.safetensors') == v['sha256'] for v in identities.values())
    validation.update(contexts_per_model=len(plan), models=13, all_predictions_finite=True,
                      exact_prior_plan_reuse=True, prior_endpoint_metric_max_error=max(checks),
                      original_checkpoint_hashes_unchanged=True, training_batch_matched=True,
                      held_out=False, closed_loop=False, limitations=manifest['limitations'])
    write_json(out / 'validation.json', validation)
    (out / 'COMPLETE').write_text('All matched checkpoint curves complete. Exploratory training-domain offline evaluation.\n')
    print(macro[['arm', 'step', 'task', 'source', 'planar_rmse_mm', 'signed_toward_slot_mm']].to_string(index=False))


if __name__ == '__main__':
    main()
