"""Separate fixed slotward offset from growing deviation during descent."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path('/home/eslab/lerobot')
sys.path.insert(0,str(ROOT/'project/scripts/tools'))
from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_transport_direction import table

reference=ROOT/'outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1'
evaluation=reference/'evaluation';geometry=reference/'direction_evaluation'
out=ROOT/'var/research/task2_slot_drift_20261017';out.mkdir(parents=True,exist_ok=False)
manifest=json.loads((evaluation/'manifest.json').read_text())
meta=json.loads((geometry/'validation.json').read_text())
fk=URDFFK(meta['urdf']);validation=fk.validate()
normal=np.array(meta['table_plane_normal']);plane=np.eye(3)-np.outer(normal,normal)
slots=pd.read_csv(geometry/'task1_slot_references.csv')
slots=slots[(slots.source=='branch')&(slots.tcp_local_z_offset_m==0)].set_index('color')
segments=pd.read_csv(evaluation/'segments.csv');segments=segments[segments.source=='branch']
raw=table(Path('/home/eslab/.cache/huggingface/lerobot/eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged'))
actions={int(ep):np.stack(part.sort_values('frame_index').action) for ep,part in raw.groupby('episode_index')}
contexts={}
for i,p in enumerate(manifest['plan']):contexts.setdefault(p['segment_id'],[]).append((i,p))
models=[s.split('=',1)[0] for s in manifest['config']['model']]
prior=pd.read_csv(geometry/'single_chunk_comparison/segment_scores.csv')
rows=[];curves=[];excluded=[]
for model in models:
    predictions=np.load(evaluation/f'{model}_actions.npy',mmap_mode='r')
    for s in segments.to_dict('records'):
        release=int(s['release_frame']);start=int(s['start_frame'])
        truth=actions[s['episode']]
        axis=plane@(slots.loc[s['color'],['x_m','y_m','z_m']].to_numpy(float)-fk.points(truth[release]))
        if np.linalg.norm(axis)<=.005:
            excluded.append(dict(model=model,episode=s['episode'],color=s['color'],
                reason='Task1 slot and Task2 release reference are within5mm; direction not reliably identifiable.'))
            continue
        axis/=np.linalg.norm(axis)
        i,p=next((i,p) for i,p in contexts[s['segment_id']] if 0<=release-p['frame']<p['horizon'])
        offset=release-p['frame']
        single=predictions[i,:offset+1]
        single_ref=truth[p['frame']:release+1]
        dense=np.full((release-start+1,6),np.nan)
        counts=np.zeros(len(dense),int)
        for k,c in contexts[s['segment_id']]:
            first=c['frame']-start
            n=min(c['short_horizon'],len(dense)-first)
            if n>0:
                dense[first:first+n]=predictions[k,:n]
                counts[first:first+n]+=1
        assert np.isfinite(dense).all() and (counts==1).all()
        for protocol,pred,ref in [('single_chunk',single,single_ref),('refreshed_first5',dense,truth[start:release+1])]:
            predicted=fk.points(pred)@plane@axis*1000
            demonstrated=fk.points(ref)@plane@axis*1000
            error=predicted-demonstrated
            early=float(error[:5].mean());late=float(error[-5:].mean())
            near=float(error[-15:].mean())
            if protocol=='single_chunk':
                old=prior[(prior.model==model)&(prior.episode==s['episode'])].iloc[0]
                assert np.isclose(near,old.signed_toward_slot_mm,atol=1e-9)
            rows.append(dict(model=model,protocol=protocol,episode=s['episode'],color=s['color'],
                start_signed_mm=early,end_signed_mm=late,last15_signed_mm=near,
                excess_slotward_motion_mm=late-early,
                predicted_slotward_motion_mm=float(predicted[-5:].mean()-predicted[:5].mean()),
                demonstrated_slotward_motion_mm=float(demonstrated[-5:].mean()-demonstrated[:5].mean()),
                any_growth_ge5mm=float(late-early>=5),frames=len(error)))
            for fraction,value in zip(np.linspace(0,1,21),np.interp(np.linspace(0,1,21),np.linspace(0,1,len(error)),error),strict=True):
                curves.append(dict(model=model,protocol=protocol,episode=s['episode'],color=s['color'],progress=fraction,signed_mm=value))
frame=pd.DataFrame(rows);frame.to_csv(out/'episode_scores.csv',index=False)
pd.DataFrame(curves).to_csv(out/'normalized_curves.csv',index=False)
rng=np.random.default_rng(20261017);summary=[]
for (model,protocol,color),part in frame.groupby(['model','protocol','color']):
    row=dict(model=model,protocol=protocol,color=color,episodes=len(part))
    for metric in ['start_signed_mm','end_signed_mm','last15_signed_mm','excess_slotward_motion_mm',
                   'predicted_slotward_motion_mm','demonstrated_slotward_motion_mm','any_growth_ge5mm']:
        v=part[metric].to_numpy();boot=rng.choice(v,(5000,len(v)),replace=True).mean(1)
        row.update({metric:float(v.mean()),metric+'_ci_low':float(np.quantile(boot,.025)),
                    metric+'_ci_high':float(np.quantile(boot,.975))})
    summary.append(row)
summary=pd.DataFrame(summary);summary.to_csv(out/'summary_by_color.csv',index=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(2,5,figsize=(18,7),constrained_layout=True)
curves=pd.DataFrame(curves)
for row,protocol in enumerate(['single_chunk','refreshed_first5']):
    for col,color in enumerate(['Red','Yellow','Wood','Green','Blue']):
        ax=axes[row,col]
        for model in ['865','822','initial_PCGrad','FP32_OFF','FP32_ON']:
            part=curves[(curves.protocol==protocol)&(curves.color==color)&(curves.model==model)].groupby('progress').signed_mm.mean()
            ax.plot(part.index,part.values,label=model)
        ax.axhline(0,color='black',lw=.7);ax.grid(alpha=.2);ax.set_title(f'{color}: {protocol}')
        ax.set_xlabel('Forecast progress' if row==0 else 'Recorded descent progress')
        ax.set_ylabel('Slotward command error(mm)')
        if col==0:ax.legend(fontsize=8)
fig.suptitle('Task2: growing slotward deviation vs initial offset; same-time demonstration reference\nSingle chunk covers~1.57s before opening; refreshed first5 covers full recorded descent; neither is a robot rollout')
fig.savefig(out/'slotward_drift.png',dpi=150);fig.savefig(out/'slotward_drift.pdf');plt.close(fig)
validation.update(input_episodes_per_model=127,models=models,direction_exclusions=excluded,
    matched_prior_last15_direction_scores=True,all_refreshed_GT_phase_frames_covered_once=True,
    definition='Excess slotward motion = mean last5 signed prediction error minus mean first5 signed prediction error. Positive means growing deviation toward the Task1 slot relative to the same Task2 demonstration.',
    limitations=['Same later Placement demos; not unseen generalization.',
        'Predicted command FK, not measured block motion, contact or closed-loop trajectories.',
        'First5 recorded-observation refresh never propagates predicted states; single forecast covers only the final~1.57s of descent.',
        'Direction alone does not prove Task1 learning caused the error; signed averages can cancel.',
        'Episode-bootstrap intervals condition on fixed checkpoints/noise/URDF/slot references; exploratory.'])
(out/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
(out/'analysis_source.py').write_bytes(Path(__file__).read_bytes());(out/'COMPLETE').write_text('Both prediction protocols audited.\n')
print(summary[summary.model.isin(['865','822','initial_PCGrad','FP32_OFF','FP32_ON'])][['model','protocol','color','episodes','start_signed_mm','end_signed_mm','excess_slotward_motion_mm','excess_slotward_motion_mm_ci_low','excess_slotward_motion_mm_ci_high']].round(3).to_string(index=False))
