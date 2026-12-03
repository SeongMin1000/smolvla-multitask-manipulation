#!/usr/bin/env python3
"""Audit saved pilot forecasts for large errors, command opening and retention.

No new inference or training. Rates describe recorded-observation command
forecasts, never physical block-placement failures or closed-loop rollouts.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_smolvla_descent_slot_direction import URDFFK
from evaluate_smolvla_pcgrad_learning_curve import build_reused_plan
from evaluate_smolvla_task1_retention import score

GROUP = ['arm', 'step', 'task', 'source', 'pilot_split']
IDENTITY = ['task', 'source', 'pilot_split', 'segment_id', 'episode', 'color', 'repeat']
PRIMARY = [
    'planar_rmse_mm', 'near_peak_mm', 'near_over10', 'near_over20',
    'release_planar_mm', 'release_height_mm', 'contains_open', 'sustained_open',
    'gripper_mae', 'release_gripper_error', 'signed_toward_slot_mm',
    'positive_slot_error_mm', 'extra_slot_displacement_mm',
]


def sustained_start(values, threshold):
    starts = np.flatnonzero(np.convolve((values >= threshold).astype(int), np.ones(3, int), 'valid') >= 3)
    return int(starts[0]) if len(starts) else None


def detailed_score(pred, ref, fk, plane, normal, offset, axis=None):
    """Score same-time last15 errors, separately from conditional opening errors."""
    assert pred.shape == ref.shape and offset >= 14 and offset < len(ref)
    pred_xyz, ref_xyz = fk.points(pred), fk.points(ref)
    error = (pred_xyz - ref_xyz) * 1000
    projected = error @ plane
    magnitude = np.linalg.norm(projected, axis=1)
    near = magnitude[offset-14:offset+1]
    row = dict(
        near_peak_mm=float(near.max()), near_over10=float((near >= 10).any()),
        near_over20=float((near >= 20).any()), near_frames_over10=float((near >= 10).mean()),
        near_frames_over20=float((near >= 20).mean()),
        whole_peak_mm=float(magnitude[:offset+1].max()),
        release_planar_mm=float(magnitude[offset]),
        release_height_mm=float(error[offset] @ normal),
        release_gripper_error=float(pred[offset, 5] - ref[offset, 5]),
        gt_contains_open=float((ref[:, 5] >= 35).any()),
        gt_sustained_open=float(sustained_start(ref[:, 5], 35) is not None),
        gt_open_post_frames=int(len(ref)-offset-1),
        signed_toward_slot_mm=np.nan, positive_slot_error_mm=np.nan,
        extra_slot_displacement_mm=np.nan, slot_peak_positive_mm=np.nan,
    )
    # The endpoint is the demonstration's opening timestamp for every model,
    # including models without an opening command in the finite forecast.
    for threshold in [25, 30, 35, 40]:
        row[f'contains_open_{threshold}'] = float((pred[:, 5] >= threshold).any())
        row[f'gt_contains_open_{threshold}'] = float((ref[:, 5] >= threshold).any())
        row[f'sustained_open_{threshold}'] = float(sustained_start(pred[:, 5], threshold) is not None)
    first = np.flatnonzero(pred[:, 5] >= 35)
    row['first_open_delay_frames'] = int(first[0])-offset if len(first) else np.nan
    row['open_planar_vs_demo_release_mm'] = float(np.linalg.norm(
        (pred_xyz[first[0]]-ref_xyz[offset]) @ plane)*1000) if len(first) else np.nan
    row['open_height_vs_demo_release_mm'] = float(
        (pred_xyz[first[0]]-ref_xyz[offset]) @ normal*1000) if len(first) else np.nan
    if axis is not None:
        along = projected[offset-14:offset+1] @ axis
        row.update(signed_toward_slot_mm=float(along.mean()),
                   positive_slot_error_mm=float(np.maximum(along, 0).mean()),
                   extra_slot_displacement_mm=float(along[-1]-along[0]),
                   slot_peak_positive_mm=float(max(0, along.max())))
    return row


def bootstrap_delta(frame, metric, rng, draws=3000):
    frame = frame[['episode', 'color', metric]].dropna()
    if frame.empty:
        return np.nan, np.nan, np.nan
    # Episodes, rather than noise draws or individual frames, are resampled.
    matrix = frame.pivot(index='episode', columns='color', values=metric).to_numpy()
    if (np.isfinite(matrix).sum(1) > 1).any():
        samples = matrix[rng.integers(len(matrix), size=(draws, len(matrix)))]
        sums = np.nansum(samples, axis=1)
        counts = np.isfinite(samples).sum(axis=1)
        means = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
        boot = np.nanmean(means, axis=1)
    else:
        boot = np.mean([rng.choice(part[metric].to_numpy(), (draws, len(part)), replace=True).mean(1)
                        for _, part in frame.groupby('color')], axis=0)
    delta = frame.groupby('color')[metric].mean().mean()
    return float(delta), float(np.quantile(boot, .025)), float(np.quantile(boot, .975))


def summarize(frame, out):
    numeric = [c for c in frame if c not in GROUP+IDENTITY+['context_id']]
    keys = GROUP+['segment_id', 'episode', 'color']
    segments = frame.groupby(keys, as_index=False)[numeric].mean()
    assert len(segments) == 4410
    segments.to_csv(out/'segment_scores.csv', index=False)
    colors = segments.groupby(GROUP+['color'], as_index=False)[numeric].mean()
    colors.to_csv(out/'summary_by_color.csv', index=False)
    macro = colors.groupby(GROUP, as_index=False)[numeric].mean()
    macro.to_csv(out/'summary_color_macro.csv', index=False)

    pooled = []
    for key, part in segments.groupby(GROUP):
        row = dict(zip(GROUP, key, strict=True), segments=len(part), episodes=part.episode.nunique())
        for metric in ['planar_rmse_mm', 'near_peak_mm', 'release_planar_mm', 'whole_peak_mm']:
            for q in [.5, .9, .95, 1.]:
                row[f'{metric}_p{int(q*100)}'] = float(part[metric].quantile(q))
        pooled.append(row)
    pd.DataFrame(pooled).to_csv(out/'pooled_segment_quantiles.csv', index=False)
    # Risk of any selected block exceeding the threshold in one physical episode.
    # Noise is averaged only AFTER taking the maximum across its block segments.
    episodes = frame.groupby(GROUP+['episode', 'repeat'], as_index=False)[['near_over10', 'near_over20']].max()
    episodes = episodes.groupby(GROUP+['episode'], as_index=False)[['near_over10', 'near_over20']].mean()
    episodes.to_csv(out/'episode_any_selected_color_risk.csv', index=False)
    episodes.groupby(GROUP, as_index=False)[['near_over10', 'near_over20']].mean().to_csv(
        out/'summary_episode_any_selected_color_risk.csv', index=False)

    rng = np.random.default_rng(20261017)
    paired = []
    transitions = []
    for step in [250, 500, 1000]:
        for candidate, reference in [('OFF','BASE'), ('GLOBAL','BASE'), ('MODULE','BASE'),
                                     ('GLOBAL','OFF'), ('MODULE','OFF'), ('MODULE','GLOBAL')]:
            new = segments[(segments.arm == candidate) & (segments.step == step)]
            old = segments[(segments.arm == reference) & (segments.step == (0 if reference == 'BASE' else step))]
            match = ['task', 'source', 'pilot_split', 'segment_id', 'episode', 'color']
            both = new.merge(old, on=match, suffixes=('_new', '_ref'), validate='one_to_one')
            assert len(both) == 441
            for group, part in both.groupby(['task', 'source', 'pilot_split']):
                identity = dict(candidate=candidate, reference=reference, step=step,
                                **dict(zip(['task','source','pilot_split'], group, strict=True)))
                for metric in PRIMARY:
                    delta = part[['episode', 'color']].copy()
                    delta[metric] = part[metric+'_new']-part[metric+'_ref']
                    mean, low, high = bootstrap_delta(delta, metric, rng)
                    if np.isfinite(mean):
                        paired.append(dict(identity, metric=metric, delta=mean, ci_low=low, ci_high=high,
                                           episodes=part.episode.nunique()))
                transitions.append(dict(identity, segments=len(part),
                    error_improved_segments=int((part.planar_rmse_mm_new < part.planar_rmse_mm_ref).sum()),
                    error_worsened_segments=int((part.planar_rmse_mm_new > part.planar_rmse_mm_ref).sum()),
                    over10_rate_reduced_segments=int((part.near_over10_new < part.near_over10_ref).sum()),
                    over10_rate_increased_segments=int((part.near_over10_new > part.near_over10_ref).sum()),
                    opening_rate_reduced_segments=int((part.contains_open_new < part.contains_open_ref).sum()),
                    opening_rate_increased_segments=int((part.contains_open_new > part.contains_open_ref).sum())))
    pd.DataFrame(paired).to_csv(out/'paired_comparisons.csv', index=False)
    pd.DataFrame(transitions).to_csv(out/'paired_segment_transitions.csv', index=False)
    segments.sort_values('near_peak_mm', ascending=False).groupby(GROUP+['color']).head(3).to_csv(
        out/'largest_error_segments.csv', index=False)
    return macro, colors


def plot_results(macro, colors, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    arms = ['BASE','OFF','GLOBAL','MODULE']
    palette = ['#6b7280','#2563eb','#ea580c','#7c3aed']
    final = macro[(macro.step == 1000) | (macro.arm == 'BASE')]
    fig, axes = plt.subplots(3, 4, figsize=(15, 10), constrained_layout=True)
    groups = [('T1','pilot_validation'),('T2','pilot_validation'),('T1','clean_reference'),('T2','clean_reference')]
    for col, (task, split) in enumerate(groups):
        part = final[(final.task == task) & (final.pilot_split == split)].set_index('arm').reindex(arms)
        for row, metric, label, factor in [(0,'planar_rmse_mm','Planar RMSE (mm)',1),
                    (1,'near_over10','Last15 peak >=10mm (%)',100),
                    (2,'contains_open','Opening within finite forecast (%)',100)]:
            ax = axes[row,col]
            ax.bar(arms, part[metric]*factor, color=palette)
            ax.set_title(f'{task}: {split}'); ax.set_ylabel(label); ax.grid(axis='y', alpha=.2)
            ax.tick_params(axis='x', rotation=20)
            if row > 0:
                ax.set_ylim(0,105)
    fig.suptitle('865 pilot: saved command forecasts; color-macro rates; no physical success claims')
    fig.savefig(out/'retention_and_tail.png', dpi=150)
    fig.savefig(out/'retention_and_tail.pdf')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for ax, split in zip(axes, ['pilot_validation','clean_reference'], strict=True):
        part = colors[(colors.task == 'T2') & (colors.pilot_split == split) &
                      ((colors.step == 1000) | (colors.arm == 'BASE'))]
        matrix = part.pivot(index='color', columns='arm', values='planar_rmse_mm').reindex(
            index=['Red','Yellow','Wood','Green','Blue'], columns=arms)
        for arm, color in zip(arms, palette, strict=True):
            ax.plot(matrix.index, matrix[arm], marker='o', label=arm, color=color)
        ax.set_title(f'Task2: {split}'); ax.set_ylabel('Last15 planar RMSE (mm)'); ax.legend(); ax.grid(alpha=.2)
    fig.savefig(out/'task2_by_color.png', dpi=150)
    fig.savefig(out/'task2_by_color.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    evaluation = args.experiment/'evaluation'
    manifest = json.loads((evaluation/'manifest.json').read_text())
    plan, _, _, parts, _ = build_reused_plan(args.reference_root)
    saved_plan = manifest['plan']
    assert len(plan) == len(saved_plan) == 869
    for original, saved in zip(plan, saved_plan, strict=True):
        assert all(original[k] == saved[k] for k in original)
    plan = saved_plan
    geometry = json.loads((args.reference_root/'direction_evaluation/validation.json').read_text())
    fk = URDFFK(geometry['urdf']); checks = fk.validate()
    normal = np.array(geometry['table_plane_normal']); plane = np.eye(3)-np.outer(normal,normal)
    slot_frame = pd.read_csv(args.reference_root/'direction_evaluation/task1_slot_references.csv')
    slots = {(r.source,r.color):np.array([r.x_m,r.y_m,r.z_m])
             for r in slot_frame.itertuples() if r.tcp_local_z_offset_m == 0}
    truth = []
    for p in plan:
        frame = p['frame']; h = p['horizon']
        truth.append(np.stack(parts[p['task'],p['source']][p['episode']].action.iloc[frame:frame+h]))
    rows = []
    checks['max_prior_score_difference'] = 0.
    input_hashes = {}
    for arm, step in [('BASE',0)]+[(arm,step) for step in [250,500,1000] for arm in ['OFF','GLOBAL','MODULE']]:
        label = f'{arm}_{step:06d}'
        print(f'Scoring {label}', flush=True)
        path = evaluation/f'{label}_actions.npy'
        input_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        predictions = np.load(path, mmap_mode='r')
        prior = pd.read_csv(evaluation/f'{label}_scores.csv')
        assert len(predictions) == len(prior) == len(plan)
        for i, (pred, ref, p) in enumerate(zip(predictions, truth, plan, strict=True)):
            h, offset = p['horizon'], p['release_offset']; pred = pred[:h]
            metrics = score(pred, ref, fk, plane, p['frame'], offset)
            axis = None
            if p['task'] == 'T2':
                axis = plane @ (slots[p['source'],p['color']]-fk.points(ref[offset]))
                # Preserve the prior protocol: near-coincident slot and stack
                # references do not define a stable directional axis.
                axis = axis/np.linalg.norm(axis) if np.linalg.norm(axis) > .005 else None
            metrics.update(detailed_score(pred, ref, fk, plane, normal, offset, axis))
            for name in ['planar_rmse_mm','arm_rmse_deg','gripper_mae','contains_open','sustained_open',
                         'signed_toward_slot_mm','positive_slot_error_mm']:
                old = prior.iloc[i][name]
                assert np.isclose(metrics[name], old, atol=1e-9, rtol=1e-10, equal_nan=True), (label,i,name)
                if np.isfinite(old):
                    checks['max_prior_score_difference'] = max(checks['max_prior_score_difference'],abs(metrics[name]-old))
            rows.append(dict(arm=arm, step=step, context_id=i,
                             **{k:p[k] for k in IDENTITY}, **metrics))
    frame = pd.DataFrame(rows)
    assert len(frame) == 8690 and not frame.duplicated(['arm','step']+IDENTITY).any()
    frame.to_csv(out/'forecast_scores.csv', index=False)
    macro, colors = summarize(frame, out)
    plot_results(macro, colors, out)
    checks.update(forecasts=len(frame), segments_per_model=441, same_prior_scores_reproduced=True,
                  ground_truth_sustained_open_rate=float(frame.gt_sustained_open.mean()),
                  forecast_input_sha256=input_hashes, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  source_experiment=str(args.experiment), source_manifest_sha256=hashlib.sha256((evaluation/'manifest.json').read_bytes()).hexdigest(),
                  protocol='Single recorded-observation forecast; last15 frames through demonstration opening. No observation refresh.',
                  aggregation='Noise averaged within segment, then segments within color, then colors equally; quantiles separately pooled across segments.',
                  thresholds='Any frame in the last15 with URDF gripper-frame planar command error >=10/20mm. Not a physical failure threshold.',
                  opening='Predicted gripper >=35 anywhere in finite chunk; sustained >=35 for3 consecutive frames. 25/30/40 sensitivity also saved.',
                  comparisons='Paired episode bootstrap3000; Clean episodes clustered across colors; branch episodes stratified by color. One training seed; exploratory, no multiplicity correction.',
                  limitations=['Pilot validation may overlap parent865 training.',
                      'Finite-forecast missing opening is right-censored, not evidence of no eventual release.',
                      'Conditional opening positions involve different subsets; not used as primary model rankings.',
                      'URDF command geometry is not measured arm or block motion; calibration/contact/tracking uncertainty excluded.',
                      'Only selected existing Clean episodes and release-detected segments; no full-task or real-world success claim.',
                      'No causal attribution of data-goal correction versus sampling, freeze scope or extra training.'])
    (out/'validation.json').write_text(json.dumps(checks, indent=2)+'\n')
    (out/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    (out/'COMPLETE').write_text('All ten saved forecasts rescored; matching prior metrics verified.\n')
    columns = GROUP+['planar_rmse_mm','near_peak_mm','near_over10','near_over20','contains_open','sustained_open']
    print(macro[(macro.step == 1000) | (macro.arm == 'BASE')][columns].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
