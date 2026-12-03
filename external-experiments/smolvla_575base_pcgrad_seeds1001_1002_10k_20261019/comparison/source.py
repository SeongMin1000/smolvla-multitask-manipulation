#!/usr/bin/env python3
"""Report both checkpoints and all three matched training seeds, without selection."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

ROOT = Path('/home/eslab/lerobot')
REFERENCE = ROOT/'var/research/575_axis_phase_losses_20261019'
IDENTITY = ['source','task','protocol','phase']
MAIN = [
    ('axis','Task1_branch','Task1','uniform_episode','all50','arm5','Task1 whole-episode arm FM'),
    ('axis','Original865_Task2','Task2','uniform_episode','all50','arm5','Task2 whole-episode arm FM'),
    ('axis','Original865_Task2','Task2','full_descent_refresh','full_descent','arm5','Task2 descent arm FM'),
    ('fk','Original865_Task2','Task2','full_descent_refresh','full_descent','positive_slot_mm','Task2 slotward error (mm)'),
    ('fk','Original865_Task2','Task2','full_descent_refresh','full_descent','planar_rmse_mm','Task2 planar error (mm)'),
    ('fk','Task1_branch','Task1','release_chunk','opening15_single_chunk','planar_rmse_mm','Task1 release error (mm)'),
]


def paired_metrics(frame,kind):
    metrics = [c for c in frame.columns if c not in ['model','training_seed','step','arm']+IDENTITY]
    left = frame[frame.arm=='OFF']; right = frame[frame.arm=='ON']
    joined = left.merge(right,on=['training_seed','step']+IDENTITY,suffixes=('_off','_on'),validate='one_to_one')
    rows = []
    for r in joined.to_dict('records'):
        for metric in metrics:
            a,b = r[metric+'_off'],r[metric+'_on']
            if pd.isna(a) and pd.isna(b):
                continue
            assert np.isfinite(a) and np.isfinite(b)
            rows.append(dict(kind=kind,**{k:r[k] for k in ['training_seed','step']+IDENTITY},metric=metric,
                off=float(a),on=float(b),delta_on_minus_off=float(b-a),
                relative_reduction_percent=float(100*(a-b)/a) if a else np.nan))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,required=True)
    args = p.parse_args(); root = args.experiment; out = root/'comparison'; out.mkdir(exist_ok=True)
    plan = json.loads((root/'replication_plan.json').read_text())
    locations = {1000:REFERENCE}
    locations.update({seed:root/f'seed{seed}/evaluation_axis' for seed in plan['seeds']})
    assert sorted(locations)==[1000,1001,1002]
    for seed in plan['seeds']:
        checks = json.loads((root/f'seed{seed}/main_controls.json').read_text())
        assert checks['steps']==10000 and checks['same_batches_augmentation_noise_time_lr']
        assert (locations[seed]/'ANALYSIS_COMPLETE').exists()
        reference_contexts = json.loads((REFERENCE/'plan.json').read_text())['contexts']
        current_contexts = json.loads((locations[seed]/'plan.json').read_text())['contexts']
        assert reference_contexts == current_contexts
    pairs = []
    for kind in ['axis','fk']:
        frames = []
        for seed,location in locations.items():
            frame = pd.read_csv(location/(kind+'_macro.csv'))
            frame['training_seed'] = seed
            frame['step'] = frame.model.str.rsplit('_',n=1).str[-1].astype(int)
            frame = frame[frame.step.isin([5000,10000])].copy()
            frame['arm'] = np.where(frame.model.str.startswith('OFF_'),'OFF','ON')
            assert set(frame.model)=={'OFF_005000','OFF_010000','GLOBAL_005000','GLOBAL_010000'}
            frames.append(frame)
        all_cases = pd.concat(frames,ignore_index=True)
        all_cases.to_csv(out/(kind+'_all_seed_macro.csv'),index=False)
        pairs.append(paired_metrics(all_cases,kind))
    paired = pd.concat(pairs,ignore_index=True)
    paired.to_csv(out/'paired_effects_per_seed.csv',index=False)
    summaries = []
    for key,group in paired.groupby(['kind','step']+IDENTITY+['metric']):
        assert sorted(group.training_seed)==[1000,1001,1002]
        row = dict(zip(['kind','step']+IDENTITY+['metric'],key),training_seeds=3,
            off_mean=float(group.off.mean()),off_seed_sd=float(group.off.std(ddof=1)),
            on_mean=float(group.on.mean()),on_seed_sd=float(group.on.std(ddof=1)),
            paired_delta_mean=float(group.delta_on_minus_off.mean()),
            paired_delta_seed_sd=float(group.delta_on_minus_off.std(ddof=1)),
            relative_reduction_mean_percent=float(group.relative_reduction_percent.mean()),
            seeds_with_lower_on=int((group.delta_on_minus_off<0).sum()),
            best_seed_delta=float(group.delta_on_minus_off.min()),worst_seed_delta=float(group.delta_on_minus_off.max()))
        summaries.append(row)
    summary = pd.DataFrame(summaries); summary.to_csv(out/'three_seed_mean_sd.csv',index=False)
    primary = []; required = []
    for kind,source,task,protocol,phase,metric,title in MAIN:
        sel = summary[(summary.kind==kind)&(summary.source==source)&(summary.task==task)&
                      (summary.protocol==protocol)&(summary.phase==phase)&(summary.metric==metric)]
        assert len(sel)==2 and set(sel.step)=={5000,10000}
        required.extend(sel.assign(description=title).to_dict('records'))
        if protocol=='uniform_episode' and metric=='arm5':
            primary.extend(sel[sel.step==10000].assign(description=title).to_dict('records'))
    pd.DataFrame(required).to_csv(out/'required_endpoints_5k_10k.csv',index=False)
    assert len(primary)==2
    conclusion = dict(
        complete_training_seeds=[1000,1001,1002],primary_10k_whole_episode_arm_losses=primary,
        primary_direction_consistent_in_both_tasks=all(r['seeds_with_lower_on']==3 for r in primary),
        interpretation='Report all seeds and both prelocked checkpoints. Consistent direction means only these three training runs on this fixed validation split; it is not a general significance/physical-success claim.',
        error_bars='Sample standard deviation across training seeds, n=3. Not frame-level or episode-bootstrap confidence intervals.',
        checkpoint_selection='None; both5k and10k reported for both arms at every seed.',
        physical_rollout=False,upload=False,
        limitations=plan['limitations'])
    (out/'conclusion.json').write_text(json.dumps(conclusion,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
    for ax,(kind,source,task,protocol,phase,metric,title) in zip(axes.flat,MAIN,strict=True):
        rows = paired[(paired.kind==kind)&(paired.step==10000)&(paired.source==source)&
                      (paired.task==task)&(paired.protocol==protocol)&(paired.phase==phase)&(paired.metric==metric)].sort_values('training_seed')
        for arm,color in [('off','#2878b5'),('on','#d76b24')]:
            ax.plot(np.arange(3),rows[arm].to_numpy(),'o-',color=color,label=arm.upper())
        ax.set_xticks(range(3),['1000','1001','1002']);ax.set_xlabel('Training seed')
        ax.set_title(title,fontsize=10);ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Prelocked10k comparison: all three training seeds; lower is closer to the reference\n'
        'Recorded-scene FM losses and FK commands only; no physical success measurement.',fontsize=11)
    fig.savefig(out/'three_seed_comparison.png',dpi=170);fig.savefig(out/'three_seed_comparison.pdf');plt.close(fig)
    shutil.copy2(__file__,out/'source.py')
    (out/'COMPLETE').write_text('Three-seed paired results and both checkpoint summaries complete.\n')
    print(pd.DataFrame(required).to_string(index=False))


if __name__=='__main__':
    main()
