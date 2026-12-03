"""Audit slotward descent bias, its tails and matched PCGrad ON/OFF pairs."""
import json
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path('/home/eslab/lerobot')
sys.path.insert(0,str(ROOT/'project/scripts/tools'))
from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_transport_direction import table

reference=ROOT/'outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1'
evaluation=reference/'evaluation';geometry=reference/'direction_evaluation'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir',type=Path,default=ROOT/'var/research/task2_slot_bias_on_off_20261017')
out=parser.parse_args().output_dir;out.mkdir(parents=True,exist_ok=False)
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
legacy_models=[s.split('=',1)[0] for s in manifest['config']['model']]
specs=[(model,evaluation/f'{model}_actions.npy',contexts,True) for model in legacy_models]
pilot=ROOT/'outputs/train/smolvla_865base_branch247_split25_fp32_pcgrad_pilot_1000step_seed42_20261016/evaluation'
pilot_plan=json.loads((pilot/'manifest.json').read_text())['plan']
pilot_contexts={}
for i,p in enumerate(pilot_plan):
    if p['task']=='T2' and p['source']=='branch':pilot_contexts.setdefault(p['segment_id'],[]).append((i,p))
for arm,step in [('BASE',0),('OFF',1000),('GLOBAL',1000),('MODULE',1000)]:
    specs.append((f'865_{arm}_{step}',pilot/f'{arm}_{step:06d}_actions.npy',pilot_contexts,False))
models=[s[0] for s in specs]
prior=pd.read_csv(geometry/'single_chunk_comparison/segment_scores.csv')
rows=[];curves=[];excluded=[]
for model,path,current_contexts,has_dense in specs:
    predictions=np.load(path,mmap_mode='r')
    pilot_prior=None if has_dense else pd.read_csv(path.with_name(path.name.replace('_actions.npy','_scores.csv')))
    for s in segments.to_dict('records'):
        release=int(s['release_frame']);start=int(s['start_frame'])
        truth=actions[s['episode']]
        axis=plane@(slots.loc[s['color'],['x_m','y_m','z_m']].to_numpy(float)-fk.points(truth[release]))
        if np.linalg.norm(axis)<=.005:
            excluded.append(dict(model=model,episode=s['episode'],color=s['color'],
                reason='Task1 slot and Task2 release reference are within5mm; direction not reliably identifiable.'))
            continue
        axis/=np.linalg.norm(axis)
        i,p=next((i,p) for i,p in current_contexts[s['segment_id']] if 0<=release-p['frame']<p['horizon'])
        offset=release-p['frame']
        single=predictions[i,:offset+1]
        single_ref=truth[p['frame']:release+1]
        protocols=[('single_chunk',single,single_ref)]
        if has_dense:
            dense=np.full((release-start+1,6),np.nan)
            counts=np.zeros(len(dense),int)
            for k,c in current_contexts[s['segment_id']]:
                first=c['frame']-start
                n=min(c['short_horizon'],len(dense)-first)
                if n>0:
                    dense[first:first+n]=predictions[k,:n]
                    counts[first:first+n]+=1
            assert np.isfinite(dense).all() and (counts==1).all()
            protocols.append(('refreshed_first5',dense,truth[start:release+1]))
        for protocol,pred,ref in protocols:
            predicted=fk.points(pred)@plane@axis*1000
            demonstrated=fk.points(ref)@plane@axis*1000
            error=predicted-demonstrated
            early=float(error[:5].mean());late=float(error[-5:].mean())
            near=float(error[-15:].mean())
            over=error>=10
            longest=current=0
            for value in over:
                current=current+1 if value else 0
                longest=max(longest,current)
            if protocol=='single_chunk':
                old=prior[(prior.model==model)&(prior.episode==s['episode'])].iloc[0] if has_dense else pilot_prior.iloc[i]
                assert np.isclose(near,old.signed_toward_slot_mm,atol=1e-9)
            rows.append(dict(model=model,protocol=protocol,episode=s['episode'],color=s['color'],
                start_signed_mm=early,end_signed_mm=late,last15_signed_mm=near,
                mean_positive_slot_error_mm=float(np.maximum(error,0).mean()),
                peak_positive_slot_error_mm=float(max(0,error.max())),
                last15_positive_slot_error_mm=float(np.maximum(error[-15:],0).mean()),
                last15_peak_positive_slot_error_mm=float(max(0,error[-15:].max())),
                toward_peak_ge5=float((error>=5).any()),
                toward_peak_ge10=float((error>=10).any()),
                toward_peak_ge20=float((error>=20).any()),
                toward_ge10_for3frames=float(longest>=3),
                toward_ge10_for5frames=float(longest>=5),
                longest_ge10_frames=longest,
                fraction_frames_ge10=float(over.mean()),
                last15_toward_peak_ge10=float((error[-15:]>=10).any()),
                growth_while_error_ge10=float(((error>=10)&(error-early>=5)).any()),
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
    for metric in [c for c in part if c not in ['model','protocol','episode','color','frames']]:
        v=part[metric].to_numpy();boot=rng.choice(v,(5000,len(v)),replace=True).mean(1)
        row.update({metric:float(v.mean()),metric+'_ci_low':float(np.quantile(boot,.025)),
                    metric+'_ci_high':float(np.quantile(boot,.975))})
    # Nonzero upper risk bounds even when no episode exceeds a threshold.
    for column in ['toward_peak_ge5','toward_peak_ge10','toward_peak_ge20',
                   'toward_ge10_for3frames','toward_ge10_for5frames']:
        n=len(part);count=int(part[column].sum());p=count/n;z=1.959963984540054
        center=(p+z*z/(2*n))/(1+z*z/n)
        half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        row.update({column+'_count':count,column+'_wilson_low':max(0,center-half),column+'_wilson_high':min(1,center+half)})
    summary.append(row)
summary=pd.DataFrame(summary);summary.to_csv(out/'summary_by_color.csv',index=False)
pairs=[]
for left,right,matched in [('FP32_ON','FP32_OFF',True),('initial_PCGrad','initial_PCGrad_OFF',True),
        ('755_ON','755_OFF',True),('865_GLOBAL_1000','865_OFF_1000',True),
        ('865_MODULE_1000','865_OFF_1000',True),('822','865',False),('FP32_OFF','822',False)]:
    both=frame[frame.model==left].merge(frame[frame.model==right],on=['protocol','episode','color'],suffixes=('_new','_ref'),validate='one_to_one')
    for (protocol,color),part in both.groupby(['protocol','color']):
        for metric in ['last15_signed_mm','mean_positive_slot_error_mm','peak_positive_slot_error_mm',
                       'toward_peak_ge10','toward_peak_ge20','excess_slotward_motion_mm']:
            delta=(part[metric+'_new']-part[metric+'_ref']).to_numpy()
            boot=rng.choice(delta,(5000,len(delta)),replace=True).mean(1)
            pairs.append(dict(candidate=left,reference=right,matched_projection_control=matched,
                protocol=protocol,color=color,episodes=len(delta),metric=metric,delta=float(delta.mean()),
                ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),
                episodes_lower=int((delta<0).sum()),episodes_higher=int((delta>0).sum())))
pd.DataFrame(pairs).to_csv(out/'paired_comparisons.csv',index=False)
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
    tail_definition='Any frame through GT opening with slotward SAME-TIME command error>=5/10/20mm. Positive part and per-episode peaks avoid signed cancellation. These thresholds are diagnostic distances, not physical failure codes.',
    sustained_tail_definition='Error>=10mm for at least3/5 consecutive forecast frames; first5 recorded-observation refresh may reset forecasts but never propagates predicted states.',
    controls='FP32_ON/OFF start822 and train15000 steps. 865_GLOBAL/MODULE/OFF start865 and train1000 steps. Legacy755 pair and initial_PCGrad pair use historical precision; no broad causal conclusion from cross-generation comparisons.',
    limitations=['Same later Placement demos; not unseen generalization.',
        'Predicted command FK, not measured block motion, contact or closed-loop trajectories.',
        'First5 recorded-observation refresh never propagates predicted states; single forecast covers only the final~1.57s of descent.',
        'Direction alone does not prove Task1 learning caused the error; signed averages can cancel.',
        'Episode-bootstrap intervals condition on fixed checkpoints/noise/URDF/slot references; exploratory.'])
(out/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
(out/'analysis_source.py').write_bytes(Path(__file__).read_bytes());(out/'COMPLETE').write_text('Both prediction protocols audited.\n')
print(summary[summary.model.isin(['865','822','initial_PCGrad','FP32_OFF','FP32_ON'])][['model','protocol','color','episodes','start_signed_mm','end_signed_mm','excess_slotward_motion_mm','excess_slotward_motion_mm_ci_low','excess_slotward_motion_mm_ci_high']].round(3).to_string(index=False))
