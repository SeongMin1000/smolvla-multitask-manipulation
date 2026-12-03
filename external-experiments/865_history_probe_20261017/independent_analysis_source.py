"""Normalizer-only control and independent rescoring of historical forecasts."""
import gc
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path('/home/eslab/lerobot');sys.path.insert(0,str(ROOT/'project/scripts/tools'))
from analyze_smolvla_gradient_conflict import prepare_torch_batch,resolve_local_path
from analyze_smolvla_transport_direction import table,COLORS
from analyze_smolvla_descent_slot_direction import URDFFK
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from evaluate_smolvla_task1_retention import CLEAN_ID,BRANCH_ID
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

out=ROOT/'var/research/865_history_probe_20261017';assert (out/'COMPLETE').exists()
m=json.loads((out/'manifest.json').read_text());models=m['models'];groups=m['groups']
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',force=True)
torch.set_num_threads(8)
source_ids={'clean':CLEAN_ID,'Task1_branch':BRANCH_ID,'Task2_later_branch':'eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged'}
roots={s:(Path(identifier) if s=='clean' else resolve_local_path(identifier)) for s,identifier in source_ids.items()}
datasets={s:LeRobotDataset(identifier,root=roots[s],return_uint8=True) for s,identifier in source_ids.items()}
cache={}
def samples(contexts):
    result=[]
    for c in contexts:
        key=c['source'],c['index']
        if key not in cache:
            sample=datasets[key[0]][key[1]]
            assert int(sample['episode_index'])==c['episode'] and int(sample['frame_index'])==c['frame']
            sample.pop('action',None);cache[key]=sample
        result.append(cache[key])
    return result

policy=load_policy_preserving_checkpoint_dtype(Path(models[0]['path']),'cuda')
native,native_post=make_pre_post_processors(policy_cfg=policy.config,pretrained_path=Path(models[0]['path']))
processor,post=make_pre_post_processors(policy_cfg=policy.config,pretrained_path=Path(models[0]['path']))
from safetensors.torch import load_file
from lerobot.processor.normalize_processor import NormalizerProcessorStep,UnnormalizerProcessorStep
replaced=[]
for pipeline,step_type,filename in [(processor,NormalizerProcessorStep,'policy_preprocessor_step_5_normalizer_processor.safetensors'),(post,UnnormalizerProcessorStep,'policy_postprocessor_step_0_unnormalizer_processor.safetensors')]:
    step=next(v for v in pipeline.steps if isinstance(v,step_type));before=step.state_dict();state=dict(before)
    new=load_file(str(Path(models[-1]['path'])/filename))
    wanted=['action.mean','action.std','observation.state.mean','observation.state.std']
    for key in wanted:state[key]=new[key]
    step.load_state_dict(state);after=step.state_dict()
    assert set(before)==set(after)
    for key in after:assert torch.equal(after[key],new[key] if key in wanted else before[key]),key
    replaced.extend(filename+':'+key for key in wanted)

saved={};native_difference=0.
for group,contexts in groups.items():
    result=[]
    for begin in range(0,len(contexts),32):
        current=contexts[begin:begin+32];raw=samples(current)
        noise=torch.stack([torch.randn(50,32,generator=torch.Generator().manual_seed(c['seed'])) for c in current]).cuda()
        if group=='clean_Red' and begin==0:
            batch=prepare_torch_batch(raw,native,torch.device('cuda'));policy.reset()
            with torch.inference_mode():baseline=native_post(policy.predict_action_chunk(batch,noise=noise.clone())).cpu().numpy()
            with np.load(out/'575_actions.npz') as old:
                native_difference=float(np.abs(baseline-old[group][:32]).max())
                assert np.allclose(baseline,old[group][:32],atol=1e-4,rtol=0)
        batch=prepare_torch_batch(raw,processor,torch.device('cuda'));policy.reset()
        with torch.inference_mode():pred=post(policy.predict_action_chunk(batch,noise=noise.clone())).cpu().numpy()
        assert np.isfinite(pred).all();result.append(pred)
    saved[group]=np.concatenate(result);logging.info('575 weights+865 normalizers: %s complete',group)
np.savez_compressed(out/'575_865stats_actions.npz',**saved)
del policy,processor,post,native,native_post,cache,datasets,saved,batch,noise,pred,baseline;gc.collect();torch.cuda.empty_cache()

parts={}
for source,root in roots.items():
    raw=table(root);wanted={c['episode'] for contexts in groups.values() for c in contexts if c['source']==source}
    parts[source]={int(ep):np.stack(p.sort_values('frame_index').action) for ep,p in raw[raw.episode_index.isin(wanted)].groupby('episode_index')}
geo=ROOT/'outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation'
slotframe=pd.read_csv(geo/'task1_slot_references.csv');slots={(r.source,r.color):np.array([r.x_m,r.y_m,r.z_m]) for r in slotframe.itertuples() if r.tcp_local_z_offset_m==0}
fk=URDFFK(m['URDF']);normal=np.array(m['normal'])
model_labels=['575','575_865stats']+[v['label'] for v in models[1:]]
rows=[]
for label in model_labels:
    grouped={}
    with np.load(out/f'{label}_actions.npz') as f:
        assert set(f.files)==set(groups)
        for group,contexts in groups.items():
            assert f[group].shape==(len(contexts),50,6) and np.isfinite(f[group]).all()
            for c,pred in zip(contexts,f[group],strict=True):
                offset=c['release_frame']-c['frame'];start=max(0,offset-14) if c['protocol']=='release_chunk' else 0
                stop=offset+1 if c['protocol']=='release_chunk' else c['horizon'];a=parts[c['source']][c['episode']]
                xyz=(fk.points(pred[start:stop])-fk.points(a[c['frame']+start:c['frame']+stop]))*1000
                planar=xyz-(xyz@normal)[:,None]*normal[None,:]
                key=c['source'],c['task'],c['protocol'],c['episode'],c['color'],c['noise_draw']
                if c['task']=='Task2':
                    axis=slots[('clean' if c['source']=='clean' else 'branch',c['color'])]-fk.points(a[c['release_frame']])
                    axis-=normal*(axis@normal);assert np.linalg.norm(axis)>.005;axis/=np.linalg.norm(axis)
                    along=xyz@axis
                else:along=np.full(len(xyz),np.nan)
                grouped.setdefault(key,[]).append((c['frame']+start,along,planar,c))
    for (source,task,protocol,episode,color,draw),values in grouped.items():
        values.sort(key=lambda v:v[0]);along=np.concatenate([v[1] for v in values]);planar=np.concatenate([v[2] for v in values])
        if protocol=='full_descent_refresh':
            frames=np.concatenate([np.arange(v[0],v[0]+len(v[1])) for v in values])
            assert np.array_equal(frames,np.arange(values[0][3]['start_frame'],values[0][3]['release_frame']+1))
        metrics=dict(planar_rmse_mm=float(np.sqrt(np.mean(np.sum(planar**2,axis=1)))))
        if task=='Task2':metrics.update(positive_slot_mm=float(np.mean((np.abs(along)+along)/2)),signed_slot_mm=float(np.mean(along)),peak_positive_slot_mm=float(max(0,along.max())),slot_ge10=float((along>=10).any()),slot_ge20=float((along>=20).any()),slot_ge10_3frames=float((np.convolve((along>=10).astype(int),np.ones(3,int),'valid')>=3).any()))
        rows.append(dict(model=label,source=source,task=task,protocol=protocol,episode=episode,color=color,noise_draw=draw,**metrics))
frame=pd.DataFrame(rows);frame.to_csv(out/'independent_episode_scores_with_stats_control.csv',index=False)
keys=['model','source','task','protocol','episode','color','noise_draw']
original=pd.read_csv(out/'episode_scores.csv').set_index(keys);independent=frame[frame.model!='575_865stats'].set_index(keys)
metrics=['positive_slot_mm','signed_slot_mm','peak_positive_slot_mm','planar_rmse_mm','slot_ge10','slot_ge20','slot_ge10_3frames'];maximum=0.
assert set(original.index)==set(independent.index)
for metric in metrics:
    x=original[metric];y=independent.loc[x.index,metric];valid=x.notna()
    assert np.allclose(x[valid],y[valid],atol=1e-9,rtol=1e-10),(metric,float((x[valid]-y[valid]).abs().max()))
    maximum=max(maximum,float((x[valid]-y[valid]).abs().max()))
episode=frame.groupby(['model','source','task','protocol','episode','color'],as_index=False)[metrics].mean()
summary=episode.groupby(['model','source','task','protocol','color'],as_index=False)[metrics].mean();summary.to_csv(out/'summary_by_color_with_stats_control.csv',index=False)
macro=summary.groupby(['model','source','task','protocol'],as_index=False)[metrics].mean();macro.to_csv(out/'summary_macro_with_stats_control.csv',index=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,3,figsize=(16,4),constrained_layout=True)
for ax,source,task,metric,protocol in [(axes[0],'clean','Task2','positive_slot_mm','full_descent_refresh'),(axes[1],'Task2_later_branch','Task2','positive_slot_mm','full_descent_refresh'),(axes[2],'Task1_branch','Task1','planar_rmse_mm','release_chunk')]:
    for color in COLORS:
        part=summary[(summary.source==source)&(summary.task==task)&(summary.protocol==protocol)&(summary.color==color)].set_index('model').reindex(model_labels)
        ax.plot(range(len(model_labels)),part[metric],marker='o',label=color)
    ax.set_title(source+': '+metric);ax.set_xticks(range(len(model_labels)),['575','575+865\nstats','10k','50k','100k','150k'],rotation=25);ax.set_ylabel('mm');ax.grid(alpha=.2)
axes[0].legend(fontsize=8);fig.suptitle('Exact865 history with normalization-only control; recorded-observation commands')
fig.savefig(out/'history_with_stats_control.png',dpi=160);fig.savefig(out/'history_with_stats_control.pdf');plt.close(fig)
validation=dict(native575_control_max_forecast_difference_deg=native_difference,independent_scores_checked=len(independent),independent_max_metric_difference=maximum,normalization_control='Same stored575 weights, config, camera mapping and all native processor steps; only state/action mean/std replaced by865.',replaced_normalizer_fields=replaced,all_dense_frames_covered_once=True)
(out/'independent_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
(out/'independent_analysis_source.py').write_bytes(Path(__file__).read_bytes())
(out/'CONTROL_COMPLETE').write_text('Normalizer-only control and independent rescoring complete.\n')
print(macro.round(6).to_string(index=False));print(json.dumps(validation,indent=2))
