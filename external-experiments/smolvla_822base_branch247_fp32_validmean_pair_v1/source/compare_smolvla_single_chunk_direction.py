#!/usr/bin/env python3
"""Evaluate the release-reaching single action chunk without observation refresh.

Uses the same saved forecasts as dense diagnostics, not new model sampling.
All reference positions and the last-0.5s score window are fixed by the demo.
Opening-command counts are not robot success rates.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_transport_direction import COLORS, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation',type=Path,required=True)
    parser.add_argument('--fk-output',type=Path,required=True)
    parser.add_argument('--urdf',type=Path,required=True)
    args = parser.parse_args()
    out = args.fk_output/'single_chunk_comparison'
    out.mkdir(exist_ok=False)
    manifest = json.loads((args.evaluation/'manifest.json').read_text())
    segments = pd.read_csv(args.evaluation/'segments.csv')
    segments = segments[segments.source=='branch']
    raw = table(Path('/home/eslab/.cache/huggingface/lerobot/eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged'))
    actions = {int(ep):np.stack(group.sort_values('frame_index').action) for ep,group in raw.groupby('episode_index')}
    fk = URDFFK(args.urdf)
    checks = fk.validate()
    slot_rows = pd.read_csv(args.fk_output/'task1_slot_references.csv')
    slots = slot_rows[(slot_rows.source=='branch')&(slot_rows.tcp_local_z_offset_m==0)].set_index('color')
    normal = np.array(json.loads((args.fk_output/'validation.json').read_text())['table_plane_normal'])
    plane = np.eye(3)-np.outer(normal,normal)
    plan = {}
    for index,context in enumerate(manifest['plan']):plan.setdefault(context['segment_id'],[]).append(index)
    labels = [spec.split('=',1)[0] for spec in manifest['config']['model']]
    rows = []
    for label in labels:
        forecasts = np.load(args.evaluation/f'{label}_actions.npy',mmap_mode='r')
        assert forecasts.shape==(len(manifest['plan']),50,6) and np.isfinite(forecasts).all()
        for segment in segments.to_dict('records'):
            release = int(segment['release_frame'])
            i = next(i for i in plan[segment['segment_id']] if 0<=release-manifest['plan'][i]['frame']<manifest['plan'][i]['horizon'])
            context = manifest['plan'][i]
            offset = release-context['frame']
            reference = actions[segment['episode']]
            target = fk.points(reference[release])
            slot = slots.loc[segment['color'],['x_m','y_m','z_m']].to_numpy(dtype=float)
            axis = plane@(slot-target)
            separation = np.linalg.norm(axis)
            axis = axis/separation if separation>.005 else np.full(3,np.nan)
            command = forecasts[i,:context['horizon']]
            actual = fk.points(command)
            truth = fk.points(reference[context['frame']:context['frame']+context['horizon']])
            error = (actual-truth)@plane*1000
            near = error[max(0,offset-14):offset+1]
            assert len(near)==15
            along = near@axis
            opens = np.flatnonzero(command[:,5]>=35)
            first = int(opens[0]) if len(opens) else None
            open_error = (actual[first]-target)@plane*1000 if first is not None else np.full(3,np.nan)
            rows.append(dict(model=label,color=segment['color'],episode=segment['episode'],
                segment_id=segment['segment_id'],anchor_frame=context['frame'],seed=context['seed'],
                anchor_lead_frames=offset,direction_identifiable=separation>.005,
                signed_toward_slot_mm=float(along.mean()),along_slot_mae_mm=float(np.abs(along).mean()),
                planar_rmse_mm=float(np.sqrt((near**2).sum(1).mean())),
                release_signed_mm=float(error[offset]@axis),release_planar_mm=float(np.linalg.norm(error[offset])),
                contains_open_command=first is not None,first_open_delay_frames=first-offset if first is not None else np.nan,
                open_command_signed_vs_demo_release_mm=float(open_error@axis),
                open_command_planar_vs_demo_release_mm=float(np.linalg.norm(open_error))))
    scores = pd.DataFrame(rows)
    assert len(scores)==len(labels)*127
    scores.to_csv(out/'segment_scores.csv',index=False)
    rng = np.random.default_rng(20261015)
    rows = []
    for (label,color),group in scores.groupby(['model','color']):
        row = dict(model=label,color=color,episodes=len(group),direction_episodes=int(group.direction_identifiable.sum()),
                   open_command_count=int(group.contains_open_command.sum()),
                   open_command_fraction=float(group.contains_open_command.mean()))
        for metric in ['signed_toward_slot_mm','along_slot_mae_mm','planar_rmse_mm','release_signed_mm','release_planar_mm',
                       'first_open_delay_frames','open_command_signed_vs_demo_release_mm','open_command_planar_vs_demo_release_mm']:
            values = group[metric].dropna().to_numpy()
            row[metric] = float(values.mean()) if len(values) else np.nan
            if metric in ['signed_toward_slot_mm','planar_rmse_mm']:
                boot = rng.choice(values,(5000,len(values)),replace=True).mean(1)
                row[metric+'_ci_low'] = np.quantile(boot,.025)
                row[metric+'_ci_high'] = np.quantile(boot,.975)
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out/'summary_by_color.csv',index=False)
    summary.groupby('model').mean(numeric_only=True).to_csv(out/'summary_color_macro.csv')
    comparisons = []
    for left,right in [('822','865'),('initial_PCGrad','822'),('initial_PCGrad','865'),('755_ON','755_OFF'),('initial_PCGrad','initial_PCGrad_OFF'),('FP32_ON','FP32_OFF'),('FP32_OFF','822'),('FP32_ON','822')]:
        if left not in labels or right not in labels:continue
        merged = scores[scores.model==left].merge(scores[scores.model==right],on=['episode','color'],suffixes=('_left','_right'),validate='one_to_one')
        for color,group in merged.groupby('color'):
            for metric in ['signed_toward_slot_mm','along_slot_mae_mm','planar_rmse_mm']:
                delta=(group[metric+'_left']-group[metric+'_right']).dropna().to_numpy()
                boot=rng.choice(delta,(5000,len(delta)),replace=True).mean(1)
                comparisons.append(dict(left=left,right=right,color=color,metric=metric,episodes=len(delta),
                    delta=float(delta.mean()),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
    pd.DataFrame(comparisons).to_csv(out/'paired_comparisons.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    palette=['#64748b','#16a34a','#2563eb','#0891b2','#7c3aed','#f97316','#dc2626','#a16207','#059669']
    fig,axes=plt.subplots(1,3,figsize=(18,5),constrained_layout=True)
    for ax,metric,title in zip(axes,['signed_toward_slot_mm','planar_rmse_mm','open_command_fraction'],
        ['Signed error toward Task1 slot (URDF mm)','Total planar RMSE (URDF mm)','Chunk contains opening command (%)']):
        for j,label in enumerate(labels):
            values=summary[summary.model==label].set_index('color').loc[COLORS]
            width=.8/len(labels);x=np.arange(5)+(j-(len(labels)-1)/2)*width
            ax.bar(x,values[metric]*(100 if metric=='open_command_fraction' else 1),width=width,label=label,color=palette[j])
        ax.axhline(0,color='black',lw=.8);ax.set_xticks(np.arange(5),COLORS);ax.set_title(title);ax.grid(axis='y',alpha=.2)
    axes[0].legend(fontsize=8);axes[2].set_ylim(0,105)
    fig.suptitle('Task2 later Placement127: one release-reaching forecast; no observation refresh; not physical success')
    fig.savefig(out/'all_models_all_colors.png',dpi=160);fig.savefig(out/'all_models_all_colors.pdf');plt.close(fig)
    checks.update(models=labels,episodes_per_model=127,forecasts=len(scores),
        mean_anchor_lead_seconds=float(scores.anchor_lead_frames.mean()/30),
        protocol='Earliest saved context whose <=50-action forecast contains demo opening; score the last15 frames ending at demo opening without refresh.',
        opening_definition='Any predicted gripper command >=35 within the forecast, including up to two available frames after demo opening. Not release success or on-time opening.',
        uncertainty='Episode bootstrap conditional on fixed models, noise seeds, URDF and slot reference estimates; exploratory, no multiple-comparison correction.',
        limitations=['Same later training-domain demos, not unseen generalization.','Gripper-frame command positions, not block position or contact simulation.',
                     'Missing opening is censored by a finite forecast window, not proof that the model would never open.',
                     'Opening-position errors are conditional on chunks containing an opening command; subsets differ between models.',
                     'Signed mean can cancel; use along-slot MAE and total planar RMSE alongside it.'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'validation.json').write_text(json.dumps(checks,indent=2))
    (out/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    for metric in ['signed_toward_slot_mm','planar_rmse_mm','open_command_fraction']:
        pivot=summary.pivot(index='model',columns='color',values=metric).reindex(index=labels,columns=COLORS)
        pivot.to_csv(out/(metric+'.csv'));print(metric);print(pivot.round(3).to_string())
    # Keep the pending OFF comparison on the same expanded evaluation protocol.
    import subprocess
    import sys
    subprocess.run([sys.executable,str(Path(__file__).with_name('analyze_smolvla_chunk_tail_errors.py')),
        '--evaluation',str(args.evaluation),'--comparison',str(out),'--urdf',str(args.urdf)],check=True)


if __name__=='__main__':main()
