#!/usr/bin/env python3
"""Match FP32 step-zero precision and endpoint batching, then summarize curves.

The initial curve runner reuses historical endpoint arrays. This independent
pass recomputes the initial FP32 policy and both final policies using exactly
the same batches as the intermediate checkpoints. Existing endpoint arrays
are retained for numerical cross-checking.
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

from evaluate_smolvla_pcgrad_learning_curve import (
    METRICS, STEPS, URDFFK, audit_training, build_reused_plan, get_scores,
    load_policy_preserving_checkpoint_dtype, make_pre_post_processors,
    prepare_torch_batch, sha, summarize, write_json, LeRobotDataset,
)


def auc_bootstrap(frame):
    """Keep physical-episode dependence across all saved steps and colors."""
    rng = np.random.default_rng(20261017)
    rows = []
    for (task, source), group in frame.groupby(['task', 'source']):
        for metric in ['planar_rmse_mm', 'arm_rmse_deg', 'along_slot_mae_mm']:
            point = group.groupby(['step', 'arm', 'episode', 'color', 'segment_id'], as_index=False)[metric].mean()
            both = point[point.arm == 'ON'].merge(point[point.arm == 'OFF'],
                on=['step', 'episode', 'color', 'segment_id'], suffixes=('_on', '_off'))
            if both[metric+'_on'].notna().sum() == 0:
                continue
            both['delta'] = both[metric+'_on'] - both[metric+'_off']
            matrix = both.pivot(index=['episode', 'color', 'segment_id'], columns='step', values='delta').reindex(columns=STEPS).dropna(how='all')
            assert matrix.notna().all().all()
            values = np.column_stack([np.zeros(len(matrix)), matrix.to_numpy()])
            integrated = np.trapz(values, [0]+STEPS, axis=1) / 15000
            per = matrix.reset_index()[['episode', 'color', 'segment_id']]
            per['delta'] = integrated
            if source == 'clean':
                m = per.pivot(index='episode', columns='color', values='delta').to_numpy()
                sampled = m[rng.integers(len(m), size=(10000, len(m)))]
                boot = np.nanmean(np.nanmean(sampled, axis=1), axis=1)
            else:
                boot = np.mean([rng.choice(g.delta.to_numpy(), (10000, len(g)), replace=True).mean(1)
                                for _, g in per.groupby('color')], axis=0)
            rows.append(dict(task=task, source=source, metric=metric,
                             on_minus_off_auc=per.groupby('color').delta.mean().mean(),
                             ci_low=np.quantile(boot, .025), ci_high=np.quantile(boot, .975),
                             interpretation='Step-normalized AUC; paired physical-episode bootstrap; one training seed; exploratory.'))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', force=True)
    torch.set_num_threads(8)
    root, out = args.experiment.resolve(), args.output_dir.resolve()
    file_handler = logging.FileHandler(out / 'finalization.log')
    file_handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    logging.getLogger().addHandler(file_handler)
    assert (out / 'COMPLETE').exists(), 'Wait for the initial complete curve run.'
    configs, audit, logs = audit_training(root)
    plan, roots, identifiers, parts, _ = build_reused_plan(root)
    manifest = json.loads((out / 'manifest.json').read_text())
    assert manifest['plan'] == plan and args.batch_size == manifest['inference_batch_size']
    geometry = json.loads((root / 'direction_evaluation/validation.json').read_text())
    fk = URDFFK(geometry['urdf']); fk.validate()
    normal = np.array(geometry['table_plane_normal']); plane = np.eye(3)-np.outer(normal, normal)
    slots_df = pd.read_csv(root / 'direction_evaluation/task1_slot_references.csv')
    slots = {(r.source, r.color): np.array([r.x_m, r.y_m, r.z_m]) for r in slots_df.itertuples()
             if r.tcp_local_z_offset_m == 0}
    raw_cache = {}
    datasets = {k: LeRobotDataset(identifiers[k], root=v, return_uint8=True) for k, v in roots.items()}
    for p in plan:
        key = p['task'], p['source'], p['index']
        if key not in raw_cache:
            raw_cache[key] = datasets[key[:2]][p['index']]
    original = pd.read_csv(out / 'forecast_scores.csv')
    corrected = [original[~original.step.isin([0, 15000])]]
    checks, identities = [], {}
    for step, arm in [(0, 'BASE'), (15000, 'ON'), (15000, 'OFF')]:
        label = f'MATCHED_{arm}_{step:06d}'
        path = Path(configs['ON']['policy_path']) if step == 0 else root / arm / 'checkpoints/015000/pretrained_model'
        identities[label] = dict(path=str(path), sha256=sha(path / 'model.safetensors'))
        dest = out / f'{label}_actions.npy'
        if dest.exists():
            predictions = np.load(dest)
        else:
            logging.info('Loading %s', label)
            policy = load_policy_preserving_checkpoint_dtype(path, 'cuda')
            trainable = [p for p in policy.parameters() if p.requires_grad]
            assert len(trainable) == 153 and sum(p.numel() for p in trainable) == 99849312
            if step == 0:
                # Exact same conversion used before the first optimizer update.
                for p in trainable:
                    p.data = p.data.float()
            assert all(p.dtype == torch.float32 for p in trainable)
            processor, postprocessor = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=path)
            predictions = np.empty((len(plan), 50, 6), dtype=np.float32)
            for begin in range(0, len(plan), args.batch_size):
                current = plan[begin:begin+args.batch_size]
                raw = [raw_cache[p['task'], p['source'], p['index']] for p in current]
                batch = prepare_torch_batch(raw, processor, torch.device('cuda')); batch.pop('action', None)
                noise = torch.stack([torch.randn(50, 32, generator=torch.Generator().manual_seed(p['seed']))
                                     for p in current]).cuda()
                policy.reset()
                with torch.inference_mode():
                    pred = postprocessor(policy.predict_action_chunk(batch, noise=noise)).cpu().numpy()
                assert np.isfinite(pred).all()
                predictions[begin:begin+len(current)] = pred
                if begin % (args.batch_size*10) == 0:
                    logging.info('%s %d/%d', label, begin+len(current), len(plan))
            np.save(dest, predictions)
            del policy, processor, postprocessor, trainable, batch, raw, noise, pred
            gc.collect(); torch.cuda.empty_cache()
        assert predictions.shape == (len(plan), 50, 6) and np.isfinite(predictions).all()
        scores = get_scores(predictions, plan, parts, fk, plane, slots, arm, step)
        scores.to_csv(out / f'{label}_scores.csv', index=False)
        corrected.append(scores)
        old = original[(original.step == step) & (original.arm == arm)]
        for (task, source), group in scores.groupby(['task', 'source']):
            previous = old[(old.task == task) & (old.source == source)]
            for metric in ['planar_rmse_mm', 'arm_rmse_deg']:
                checks.append(dict(step=step, arm=arm, task=task, source=source, metric=metric,
                    original_cached_mean=previous.groupby('color')[metric].mean().mean(),
                    matched_mean=group.groupby('color')[metric].mean().mean(),
                    difference=group.groupby('color')[metric].mean().mean()-previous.groupby('color')[metric].mean().mean(),
                    changed='BF16-to-FP32 initial expert computation' if step == 0 else 'Identical batching to the intermediate checkpoints'))
        write_json(out / 'finalization_status.json', dict(completed=label, time=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    frame = pd.concat(corrected, ignore_index=True)
    frame.to_csv(out / 'matched_forecast_scores.csv', index=False)
    pd.DataFrame(checks).to_csv(out / 'precision_and_endpoint_batch_checks.csv', index=False)
    macro = summarize(out, frame, logs)
    auc_bootstrap(frame).to_csv(out / 'paired_auc.csv', index=False)
    assert all(sha(Path(v['path'])/'model.safetensors') == v['sha256'] for v in identities.values())
    validation = json.loads((out / 'validation.json').read_text())
    validation.update(initial_expert_fp32_matches_training=True, all_checkpoints_same_inference_batches=True,
                      endpoint_recomputed=True, finalization_source_sha256=sha(__file__),
                      finalization_weight_identities=identities,
                      primary_scores='matched_forecast_scores.csv; supersedes cached endpoints in forecast_scores.csv')
    write_json(out / 'validation.json', validation)
    (out / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    write_json(out / 'finalization_config.json', dict(initial_expert_fp32=True, endpoint_batch_matched=True,
                                                     plan_sha256=sha(out/'manifest.json'), batch_audit=audit))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pair = pd.read_csv(out / 'paired_comparisons.csv')
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for row, task in enumerate(['T1', 'T2']):
        for col, source in enumerate(['branch', 'clean']):
            ax = axes[row, col]
            d = pair[(pair.task == task) & (pair.source == source) & (pair.metric == 'planar_rmse_mm')].sort_values('step')
            ax.errorbar(d.step, d.on_minus_off,
                        yerr=np.stack([d.on_minus_off-d.ci_low, d.ci_high-d.on_minus_off]), marker='o', capsize=3)
            ax.axhline(0, color='black', linewidth=1); ax.set_title(f'{task}: {source}')
            ax.set_xlabel('Additional training steps'); ax.set_ylabel('ON minus OFF planar RMSE (URDF mm)')
            ax.grid(alpha=.25)
    fig.suptitle('Paired differences: below zero favors ON; exploratory episode intervals, one training seed')
    fig.savefig(out/'paired_learning_curves.png', dpi=160); fig.savefig(out/'paired_learning_curves.pdf'); plt.close(fig)
    (out / 'FINAL_COMPLETE').write_text('FP32 initial policy and inference batch matched across every checkpoint.\n')
    print(macro[['arm', 'step', 'task', 'source', 'planar_rmse_mm']].to_string(index=False))


if __name__ == '__main__':
    main()
