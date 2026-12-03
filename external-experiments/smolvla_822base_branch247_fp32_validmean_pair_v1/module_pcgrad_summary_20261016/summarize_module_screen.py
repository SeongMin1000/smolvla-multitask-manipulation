import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

root=Path('/home/eslab/lerobot/outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1')
out=root/'module_pcgrad_summary_20261016'
out.mkdir(exist_ok=False)
runs=[(2e-6,root/'module_pcgrad_screen_v1_20261016'),(1e-7,root/'module_pcgrad_screen_lr1e7_v1_20261016')]
assert (runs[1][1]/'independent_validation.json').exists()
parts=[];geometry=[]
for lr,path in runs:
    assert (path/'COMPLETE').exists()
    parts.append(pd.read_csv(path/'paired_macro_changes.csv',dtype={'model':str}).assign(lr=lr))
    g=pd.read_csv(path/'update_geometry.csv',dtype={'model':str})
    for model,group in g.groupby('model'):
        geometry.append(dict(lr=lr,model=model,conditions=len(group),
            global_projection_conditions=int(group.global_conflict.sum()),
            module_projection_conditions=int((group.negative_modules>0).sum()),
            global_update_angle_vs_OFF_mean=group.GLOBAL_update_angle_vs_OFF.mean(),
            module_update_angle_vs_OFF_mean=group.MODULE_update_angle_vs_OFF.mean(),
            max_gradient_preclip_norm=group.filter(like='_preclip_norm').max().max()))
changes=pd.concat(parts,ignore_index=True)
changes.to_csv(out/'all_macro_comparisons.csv',index=False)
rows=[]
for (lr,model,candidate),group in changes[changes.reference=='OFF'].groupby(['lr','model','candidate']):
    t1=group[group.task=='Task1'].iloc[0];t2=group[group.task=='Task2'].iloc[0]
    rows.append(dict(lr=lr,model=model,candidate=candidate,
        Task1_planar_delta_mm=t1.planar_rmse_mm,Task2_planar_delta_mm=t2.planar_rmse_mm,
        Task2_positive_slot_error_delta_mm=t2.positive_slot_error_mm,
        Task2_abs_slot_error_delta_mm=t2.along_slot_mae_mm,
        both_planar_errors_lower=bool(t1.planar_rmse_mm<0 and t2.planar_rmse_mm<0)))
summary=pd.DataFrame(rows)
summary.to_csv(out/'comparison_against_OFF.csv',index=False)
pd.DataFrame(geometry).to_csv(out/'projection_geometry.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(12,5.4),constrained_layout=True)
for ax,model in zip(axes,['865','822'],strict=True):
    group=summary[summary.model==model]
    xmax=max(abs(group.Task1_planar_delta_mm).max()*1.3,1e-6)
    ymax=max(abs(group.Task2_planar_delta_mm).max()*1.3,1e-6)
    ax.set_xlim(-xmax,xmax);ax.set_ylim(-ymax,ymax)
    ax.add_patch(Rectangle((-xmax,-ymax),xmax,ymax,facecolor='#d1fae5',alpha=.5))
    for row in group.itertuples():
        color='#2563eb' if row.lr==2e-6 else '#e76f00'
        marker='o' if row.candidate=='GLOBAL' else 's'
        ax.scatter(row.Task1_planar_delta_mm,row.Task2_planar_delta_mm,s=80,color=color,marker=marker,
            edgecolor='white',linewidth=.6,label=f'{row.candidate}, lr={row.lr:g}')
    ax.axhline(0,color='black',linewidth=1);ax.axvline(0,color='black',linewidth=1)
    ax.set_title(f'Base {model}');ax.set_xlabel('Task1 position error minus OFF (URDF mm)')
    ax.set_ylabel('Task2 position error minus OFF (URDF mm)');ax.grid(alpha=.2)
    ax.legend(fontsize=8,loc='upper right')
fig.suptitle('One-step screening: lower-left improves both position errors; recorded observations, not robot rollouts',fontsize=11)
fig.savefig(out/'task_tradeoff.png',dpi=160);fig.savefig(out/'task_tradeoff.pdf');plt.close(fig)
validation=dict(total_conditions=120,total_one_step_candidates=360,
    batch='16Task1+16Task2;microbatch8',module_count=21,
    tests='11 focused tests passed; independent NumPy block projections included.',
    independent_validation=json.loads((runs[1][1]/'independent_validation.json').read_text()),
    original_checkpoints_unchanged=all(json.loads((p/'validation.json').read_text())['original_files_unchanged'] for _,p in runs),
    mean_both_planar_errors_lower_than_OFF_any_candidate=bool(summary.both_planar_errors_lower.any()),
    interpretation='Exploratory fresh-AdamW one-step action prediction screening. Lower mean error in one task can coexist with higher error in the other. This does not establish long-run training efficacy or physical success.')
(out/'validation.json').write_text(json.dumps(validation,indent=2))
(out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
(out/'COMPLETE').write_text('Two-learning-rate module-PCGrad screen summarized.\n')
print(summary.to_string(index=False))
