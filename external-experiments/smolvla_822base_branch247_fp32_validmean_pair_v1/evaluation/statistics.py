#!/usr/bin/env python3
"""Frame-complete hover-to-release summaries and paired episode uncertainty."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_smolvla_transport_direction import COLORS, JOINTS, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    out = args.output_dir
    if not (out / 'COMPLETE').exists():
        raise ValueError('Evaluation not complete')
    manifest = json.loads((out / 'manifest.json').read_text())
    plan = manifest['plan']
    segments = pd.read_csv(out / 'segments.csv')
    segments_by_id = segments.set_index('segment_id')
    roots = {'clean': Path('eslab1234/smolvla_rwfm_general_masked575_topgrasp_755ep_v1'),
             'branch': Path('/home/eslab/.cache/huggingface/lerobot/eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged')}
    actions = {}
    for source, root in roots.items():
        raw = table(root)
        if source == 'clean':
            raw = raw[(raw.episode_index >= 353) & (raw.episode_index < 575)]
        actions[source] = {int(ep): np.stack(p.sort_values('frame_index').action) for ep, p in raw.groupby('episode_index')}
        del raw
    indices = {}
    for i, context in enumerate(plan):
        indices.setdefault(context['segment_id'], []).append(i)
    labels = [spec.split('=', 1)[0] for spec in manifest['config']['model']]
    native = pd.read_csv(out / 'predictions.csv', dtype={'model': str}, low_memory=False)
    assert len(native) == len(plan)*len(labels)
    scores, binned, landmark_scores = [], [], []
    for label in labels:
        predicted = np.load(out / f'{label}_actions.npy', mmap_mode='r')
        assert predicted.shape == (len(plan), 50, 6)
        assert np.isfinite(predicted).all()
        contexts = native[native.model == label]
        assert len(contexts) == len(plan)
        assert contexts['seed'].tolist() == [item['seed'] for item in plan]
        for segment_id, ids in indices.items():
            segment = segments_by_id.loc[segment_id]
            start, stop = int(segment.start_frame), int(segment.end_frame)
            ref = actions[segment.source][int(segment.episode)][start:stop+1]
            dense = np.full_like(ref, np.nan)
            covered = np.zeros(len(ref), dtype=int)
            for i in ids:
                context = plan[i]
                offset, count = context['frame']-start, context['short_horizon']
                dense[offset:offset+count] = predicted[i, :count]
                covered[offset:offset+count] += 1
            assert np.all(covered == 1), f'Non-uniform phase coverage {segment_id}'
            assert np.isfinite(dense).all()
            error = dense-ref
            base = dict(model=label, segment_id=segment_id, source=segment.source, episode=int(segment.episode), color=segment.color)

            def metrics(err, actual, reference):
                pre = reference[:, 5] < 35
                post = ~pre
                return dict(arm_rmse=float(np.sqrt((err[:, :5]**2).mean())),
                            pan_mae=float(np.abs(err[:, 0]).mean()), pan_bias=float(err[:, 0].mean()),
                            pan_abs_p95=float(np.quantile(np.abs(err[:, 0]), .95)),
                            descent_joints_rmse=float(np.sqrt((err[:, 1:4]**2).mean())),
                            roll_mae=float(np.abs(err[:, 4]).mean()), gripper_mae=float(np.abs(err[:, 5]).mean()),
                            early_open_rate=float(np.mean(actual[pre, 5] >= 35)) if pre.any() else float('nan'),
                            missed_open_rate=float(np.mean(actual[post, 5] < 35)) if post.any() else float('nan'))

            release_local = int(segment.release_frame)-start
            near = error[max(0, release_local-14):release_local+1]
            scores.append(dict(**base, frames=len(ref), **metrics(error, dense, ref),
                               near_release_arm_rmse=float(np.sqrt((near[:, :5]**2).mean())),
                               near_release_pan_mae=float(np.abs(near[:, 0]).mean()),
                               near_release_descent_joints_rmse=float(np.sqrt((near[:, 1:4]**2).mean())),
                               release_pan_error=float(error[release_local, 0]),
                               release_pan_abs=float(abs(error[release_local, 0]))))
            for name, lo, hi in [('early', 0, 1/3), ('middle', 1/3, 2/3), ('late', 2/3, 1.000001)]:
                fraction = np.arange(len(ref))/max(1, len(ref)-1)
                mask = (fraction >= lo) & (fraction < hi)
                binned.append(dict(**base, phase=name, **metrics(error[mask], dense[mask], ref[mask])))
            # First chunk from the aligned hover, and first release-reaching chunk.
            release = int(segment.release_frame)
            for name, i in [('hover_entry', ids[0]),
                            ('release_forecast', next(i for i in ids if 0 <= release-plan[i]['frame'] < plan[i]['horizon']))]:
                context = plan[i]
                reference = actions[segment.source][int(segment.episode)][context['frame']:context['frame']+context['horizon']]
                actual = predicted[i, :context['horizon']]
                err = actual-reference
                row = dict(**base, landmark=name, anchor_frame=context['frame'], horizon=context['horizon'], **metrics(err, actual, reference))
                offset = release-context['frame']
                if 0 <= offset < len(actual):
                    row.update(release_arm_rmse=float(np.sqrt((err[offset, :5]**2).mean())),
                               release_pan_bias=float(err[offset, 0]), release_pan_abs=float(abs(err[offset, 0])),
                               release_predicted_open=int(actual[offset, 5] >= 35))
                    opens = np.flatnonzero(actual[:, 5] >= 35)
                    row['forecast_contains_open'] = int(len(opens) > 0)
                    if len(opens):
                        open_pose_error = actual[int(opens[0]), :5]-reference[offset, :5]
                        row.update(predicted_open_pose_rmse=float(np.sqrt((open_pose_error**2).mean())),
                                   predicted_open_pan_abs=float(abs(open_pose_error[0])),
                                   predicted_open_delay_frames=int(opens[0])-offset)
                landmark_scores.append(row)

        # Fixed illustrative episodes, chosen before evaluating model scores.
        for source, ep, color in [('clean', 370, 'Green'), ('clean', 370, 'Wood'), ('branch', 80, 'Green'), ('branch', 103, 'Wood')]:
            segment_id = f'{source}:{ep}:{color}'
            if segment_id not in indices:
                continue
            segment = segments_by_id.loc[segment_id]
            ids = indices[segment_id]
            release = int(segment.release_frame)
            release_index = next(i for i in ids if 0 <= release-plan[i]['frame'] < plan[i]['horizon'])
            for suffix, selected in [('', ids[0]), ('_release_forecast', release_index)]:
                frame = plan[selected]['frame']
                reference = actions[source][ep][frame:frame+plan[selected]['horizon']]
                filename = out / f'example_{source}_{ep}_{color}{suffix}.npz'
                values = dict(np.load(filename)) if filename.exists() else {}
                values['reference'] = reference
                values[label] = np.array(predicted[selected, :len(reference)])
                np.savez_compressed(filename, **values)

    metrics_names = ['arm_rmse', 'pan_mae', 'pan_bias', 'pan_abs_p95', 'descent_joints_rmse', 'roll_mae',
                     'gripper_mae', 'early_open_rate', 'missed_open_rate', 'near_release_arm_rmse',
                     'near_release_pan_mae', 'near_release_descent_joints_rmse', 'release_pan_error', 'release_pan_abs']
    scores = pd.DataFrame(scores)
    scores.to_csv(out / 'segment_scores.csv', index=False)
    color = scores.groupby(['model', 'source', 'color'], as_index=False)[metrics_names].mean()
    color.to_csv(out / 'summary_by_color.csv', index=False)
    macro = color.groupby(['model', 'source'], as_index=False)[metrics_names].mean()
    macro.to_csv(out / 'summary_macro.csv', index=False)
    binned = pd.DataFrame(binned)
    binned.to_csv(out / 'phase_segment_scores.csv', index=False)
    binned.groupby(['model', 'source', 'color', 'phase'], as_index=False)[[m for m in metrics_names if m in binned]].mean().to_csv(out / 'summary_by_phase.csv', index=False)
    landmark_scores = pd.DataFrame(landmark_scores)
    landmark_scores.to_csv(out / 'landmark_segment_scores.csv', index=False)
    landmark_metrics = list(dict.fromkeys([m for m in metrics_names if m in landmark_scores] + [
        'release_arm_rmse', 'release_pan_bias', 'release_pan_abs', 'release_predicted_open',
        'forecast_contains_open', 'predicted_open_pose_rmse', 'predicted_open_pan_abs', 'predicted_open_delay_frames']))
    landmark_scores.groupby(['model', 'source', 'color', 'landmark'], as_index=False)[landmark_metrics].mean().to_csv(out / 'summary_landmarks.csv', index=False)
    long = native.groupby(['model', 'source', 'episode', 'color'], as_index=False)[['long_arm_rmse','endpoint_arm_rmse','pan_change_error','descent_joints_rmse']].mean()
    long.groupby(['model','source','color'],as_index=False)[['long_arm_rmse','endpoint_arm_rmse','pan_change_error','descent_joints_rmse']].mean().to_csv(out/'summary_long_horizon.csv',index=False)

    rng = np.random.default_rng(20261015)
    comparisons = []
    pairs = [('755_ON','755_OFF'), ('755_ON','865'), ('755_OFF','865'),
             ('822','865'), ('initial_PCGrad','822'), ('725','initial_PCGrad'), ('755_ON','725'),
             ('initial_PCGrad','initial_PCGrad_OFF'), ('initial_PCGrad_OFF','822'),
             ('FP32_ON','FP32_OFF'), ('FP32_OFF','822'), ('FP32_ON','822')]
    for left, right in pairs:
        if left not in labels or right not in labels:
            continue
        merged = scores[scores.model==left].merge(scores[scores.model==right], on=['segment_id','source','episode','color'], suffixes=('_left','_right'),validate='one_to_one')
        for source, part in merged.groupby('source'):
            for metric in ['arm_rmse', 'pan_mae', 'descent_joints_rmse', 'gripper_mae', 'near_release_arm_rmse', 'near_release_pan_mae']:
                matrix = part.assign(delta=part[f'{metric}_left']-part[f'{metric}_right'])
                if source == 'clean':
                    matrix = matrix.pivot(index='episode',columns='color',values='delta').to_numpy()
                    boot = matrix[rng.integers(0,len(matrix),(5000,len(matrix)))].mean(axis=1).mean(axis=1)
                else:
                    draws=[]
                    for _, group in matrix.groupby('color'):
                        d=group.delta.to_numpy();draws.append(rng.choice(d,(5000,len(d)),replace=True).mean(axis=1))
                    boot=np.mean(draws,axis=0)
                a=part.groupby('color')[f'{metric}_left'].mean().mean();b=part.groupby('color')[f'{metric}_right'].mean().mean()
                comparisons.append(dict(source=source,metric=metric,left=left,right=right,left_mean=a,right_mean=b,delta=a-b,
                                        percent_change=100*(a/b-1),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
    comparisons=pd.DataFrame(comparisons)
    comparisons.to_csv(out/'paired_comparisons.csv',index=False)
    controls = json.loads(Path('outputs/ablation_755_on_off_865_actions_20261015/training_control_check.json').read_text())
    (out/'validation.json').write_text(json.dumps(dict(models=labels,segments=len(segments),contexts_per_model=len(plan),
            total_contexts=len(plan)*len(labels),all_selected_phase_frames_scored_once_per_model=True,
            all_predictions_finite=True,transport_excluded=True,task1_excluded=True,training_seed_count=1,
            held_out=False,closed_loop=False,cartesian_position_evaluation=False,training_controls=controls,
            training_controls_scope='755 ON/OFF only',
            matched_initial_pcgrad_control=manifest.get('matched_initial_pcgrad_control'),
            fp32_pair_controls=manifest.get('fp32_pair_controls'),
            statistics_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
    (out/'statistics.py').write_bytes(Path(__file__).read_bytes())

    palette={'865':'#64748b','822':'#16a34a','initial_PCGrad':'#2563eb','725':'#0891b2',
             '755_ON':'#7c3aed','755_OFF':'#f97316','initial_PCGrad_OFF':'#dc2626',
             'FP32_ON':'#a16207','FP32_OFF':'#059669'}
    fig,axes=plt.subplots(2,3,figsize=(16,8),constrained_layout=True)
    for row,source in enumerate(['clean','branch']):
        for ax,metric in zip(axes[row],['arm_rmse','pan_mae','descent_joints_rmse'],strict=True):
            for j,label in enumerate(labels):
                v=color[(color.model==label)&(color.source==source)].set_index('color').loc[COLORS,metric]
                width=.8/len(labels)
                ax.bar(np.arange(5)+(j-(len(labels)-1)/2)*width,v,width=width,label=label,color=palette[label])
            ax.set_xticks(np.arange(5),COLORS);ax.set_ylabel('Degrees');ax.set_title(f'{source}: {metric}');ax.grid(axis='y',alpha=.2)
    axes[0,0].legend();fig.suptitle('Task2 hover departure to release only; recorded observation supplied every 5 frames')
    fig.savefig(out/'descent_errors.png',dpi=150);fig.savefig(out/'descent_errors.pdf');plt.close(fig)
    for f in sorted(out.glob('example_*.npz')):
        values=np.load(f);fig,axes=plt.subplots(3,2,figsize=(12,9),constrained_layout=True)
        for j,ax in enumerate(axes.flat):
            ax.plot(np.arange(len(values['reference']))/30,values['reference'][:,j],color='black',label='Demonstration',linewidth=2)
            for label in labels:ax.plot(np.arange(len(values[label]))/30,values[label][:,j],color=palette[label],label=label)
            ax.set_title((JOINTS+['gripper.pos'])[j]);ax.set_xlabel('Seconds after forecast observation');ax.grid(alpha=.2)
        axes[0,0].legend();fig.suptitle(f.stem+' / one 50-step forecast, no observation refresh')
        fig.savefig(f.with_suffix('.png'),dpi=140);plt.close(fig)
    print(macro.to_string(index=False))
    print(comparisons[(comparisons.left=='755_ON')&(comparisons.right=='755_OFF')].to_string(index=False))


if __name__ == '__main__':
    main()
