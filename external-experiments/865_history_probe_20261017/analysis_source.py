"""Fixed recorded-observation inference across the exact865 training lineage."""
import gc
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path('/home/eslab/lerobot')
sys.path.insert(0,str(ROOT/'project/scripts/tools'))
from analyze_smolvla_transport_direction import COLORS,table
from analyze_smolvla_gradient_conflict import prepare_torch_batch,resolve_local_path
from analyze_smolvla_descent_slot_direction import URDFFK
from evaluate_smolvla_descent import build_segments,load_policy_preserving_checkpoint_dtype
from evaluate_smolvla_task1_retention import build_plan as task1_plan,CLEAN_ID,BRANCH_ID
from diagnose_smolvla_task1_slot_interference import slot_error_metrics
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

out=Path('/mnt/sda1/lerobot_experiments/865_history_probe_20261017')
out.mkdir(exist_ok=True)
link=ROOT/'var/research/865_history_probe_20261017'
if not link.exists():link.symlink_to(out,target_is_directory=True)
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',force=True)
handler=logging.FileHandler(out/'run.log');logging.getLogger().addHandler(handler)
torch.set_num_threads(8)
prior=ROOT/'var/research/task1_slot_interference_865_clean_20261017'
old=json.loads((prior/'manifest.json').read_text())
clean=Path(old['data_root'])
task2_id='eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged'
t2root=resolve_local_path(task2_id)
geo=ROOT/'outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation'
meta=json.loads((geo/'validation.json').read_text());fk=URDFFK(meta['urdf']);fk.validate()
normal=np.asarray(meta['table_plane_normal']);plane=np.eye(3)-np.outer(normal,normal)
slotframe=pd.read_csv(geo/'task1_slot_references.csv')
slots={(r.source,r.color):np.array([r.x_m,r.y_m,r.z_m]) for r in slotframe.itertuples() if r.tcp_local_z_offset_m==0}
raw=table(clean);raw=raw[raw.episode_index<575]
parts={'clean':{int(ep):p.sort_values('frame_index') for ep,p in raw.groupby('episode_index')}}
_,_,task1parts,task1segments,task1contexts,_=task1_plan(42,2,2)
parts['Task1_branch']=task1parts['branch']
task2segments,t2parts,_=build_segments({'clean':clean,'branch':t2root})
parts['Task2_later_branch']=t2parts['branch']
groups={f'clean_{c}':[dict(v,source='clean') for v in old['probe_contexts'][c]] for c in COLORS}
extra=[];selection={}
for ci,color in enumerate(COLORS):
    rng=np.random.default_rng(20261017+ci)
    t1=sorted(s['episode'] for s in task1segments if s['source']=='branch' and s['color']==color)
    chosen1=sorted(rng.choice(t1,5,replace=False).tolist())
    for c in task1contexts:
        if c['source']=='branch' and c['color']==color and c['episode'] in chosen1 and c['kind']=='release_chunk':
            s=next(s for s in task1segments if s['segment_id']==c['segment_id'])
            extra.append(dict(c,source='Task1_branch',task='Task1',protocol='release_chunk',
                              release_frame=s['release_frame'],start_frame=s['start_frame'],noise_draw=c['repeat']))
    pool=[]
    for s in task2segments:
        if s['source']!='branch' or s['color']!=color:continue
        a=np.stack(parts['Task2_later_branch'][s['episode']].action)
        if np.linalg.norm(plane@(slots[('branch',color)]-fk.points(a[s['release_frame']])))>.005:pool.append(s)
    chosen2=sorted(rng.choice([s['episode'] for s in pool],5,replace=False).tolist())
    selection[color]=dict(Task1_branch=chosen1,Task2_later_branch=chosen2)
    for s in pool:
        if s['episode'] not in chosen2:continue
        for frame in range(s['start_frame'],s['release_frame']+1,5):
            extra.append(dict(s,source='Task2_later_branch',task='Task2',protocol='full_descent_refresh',
                frame=frame,index=int(parts['Task2_later_branch'][s['episode']].iloc[frame]['index']),
                horizon=min(5,s['release_frame']-frame+1),noise_draw=0,seed=4000000+len(extra)))
        frame=max(s['start_frame'],s['release_frame']-47)
        for draw in range(2):
            extra.append(dict(s,source='Task2_later_branch',task='Task2',protocol='release_chunk',
                frame=frame,index=int(parts['Task2_later_branch'][s['episode']].iloc[frame]['index']),
                horizon=50,noise_draw=draw,seed=4000000+len(extra)))
groups['extra']=extra
recovered=Path('/mnt/sda1/lerobot_experiments/865_history_checkpoints_20261017')
models=[('575',0,ROOT/'outputs/train/smolvla_multitask_5blocks_v3_575ep_fullft_b16_300k/checkpoints/285000/pretrained_model')]
models += [(f'865_{step:06d}',step,recovered/f'{step:06d}') for step in [10000,50000,100000]]
models += [('865_150000',150000,Path(old['base']))]
manifest=dict(models=[dict(label=l,additional_steps=s,path=str(p)) for l,s,p in models],groups=groups,
    selected_branch_episodes=selection,original_clean_probes=old['reserved_probe_episodes'],
    primary='Original pre-correction Clean Task2 recorded-observation whole descent first5 forecasts.',
    secondary='Later Task2 Placement recordings and original additionalTask1 branch; same inputs for all checkpoints.',
    limitations=['Later Task2 red/green/wood targets and recording sessions differ from parent865 training.',
        'OriginalClean and Task1 branch were in historical training; no unseen generalization or physical success claim.',
        'No optimizer updates or gradient-based causal localization. Temporal association only.',
        'Intermediate weight artifacts use the fixed final865 preprocessing of the same training run.575 uses its native preprocessing.'],
    inference='Original stored checkpoint dtypes, fixed noise; same prompts and images; no augmentation.',
    URDF=meta['urdf'],normal=normal.tolist())
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
(out/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
identifiers={'clean':CLEAN_ID,'Task1_branch':BRANCH_ID,'Task2_later_branch':task2_id}
roots={'clean':clean,'Task1_branch':resolve_local_path(BRANCH_ID),'Task2_later_branch':t2root}
datasets={s:LeRobotDataset(identifier,root=roots[s],return_uint8=True) for s,identifier in identifiers.items()}
cache={}
for group,contexts in groups.items():
    for c in contexts:
        k=c['source'],c['index']
        if k not in cache:
            sample=datasets[k[0]][k[1]]
            assert int(sample['episode_index'])==c['episode'] and int(sample['frame_index'])==c['frame']
            sample.pop('action',None);cache[k]=sample
    logging.info('Prepared %s %d contexts',group,len(contexts))

def score(label,step,contexts,forecasts):
    grouped={}
    for c,pred in zip(contexts,forecasts,strict=True):
        offset=c['release_frame']-c['frame']
        begin=max(0,offset-14) if c['protocol']=='release_chunk' else 0
        end=offset+1 if c['protocol']=='release_chunk' else c['horizon']
        a=np.stack(parts[c['source']][c['episode']].action)
        error=(fk.points(pred[begin:end])-fk.points(a[c['frame']+begin:c['frame']+end]))@plane*1000
        reference='clean' if c['source']=='clean' else 'branch'
        axis=plane@(slots[(reference,c['color'])]-fk.points(a[c['release_frame']]))
        axis=axis/np.linalg.norm(axis) if c['task']=='Task2' else np.full(3,np.nan)
        key=c['source'],c['task'],c['protocol'],c['episode'],c['color'],c['noise_draw']
        grouped.setdefault(key,[]).append((c['frame']+begin,error,axis,c))
    rows=[]
    for (source,task,protocol,episode,color,draw),values in grouped.items():
        values.sort(key=lambda v:v[0]);error=np.concatenate([v[1] for v in values])
        if protocol=='full_descent_refresh':
            frames=np.concatenate([np.arange(v[0],v[0]+len(v[1])) for v in values])
            assert np.array_equal(frames,np.arange(values[0][3]['start_frame'],values[0][3]['release_frame']+1))
        metrics=slot_error_metrics(error,values[0][2])
        if task=='Task1':metrics={k:(v if k=='planar_rmse_mm' else float('nan')) for k,v in metrics.items()}
        rows.append(dict(model=label,additional_steps=step,source=source,task=task,protocol=protocol,
            episode=episode,color=color,noise_draw=draw,**metrics))
    return rows

allrows=[];baseline_difference=None;native_dtype_difference=None
previous=pd.read_csv(out/'episode_scores.csv') if (out/'episode_scores.csv').exists() else None
for label,step,path in models:
    if (out/f'{label}_actions.npz').exists():
        assert previous is not None
        with np.load(out/f'{label}_actions.npz') as forecasts:
            assert all(forecasts[k].shape==(len(v),50,6) and np.isfinite(forecasts[k]).all() for k,v in groups.items())
        allrows.extend(previous[previous.model==label].to_dict('records'));logging.info('Reusing complete %s forecasts',label);continue
    assert (path/'model.safetensors').exists(),path
    logging.info('Loading %s',label)
    policy=load_policy_preserving_checkpoint_dtype(path,'cuda')
    processor,postprocessor=make_pre_post_processors(policy_cfg=policy.config,pretrained_path=path)
    saved={}
    for group,contexts in groups.items():
        outputs=[]
        for begin in range(0,len(contexts),32):
            current=contexts[begin:begin+32]
            batch=prepare_torch_batch([cache[(c['source'],c['index'])] for c in current],processor,torch.device('cuda'))
            noise=torch.stack([torch.randn(50,32,generator=torch.Generator().manual_seed(c['seed'])) for c in current]).cuda()
            policy.reset()
            with torch.inference_mode():pred=postprocessor(policy.predict_action_chunk(batch,noise=noise)).cpu().numpy()
            assert np.isfinite(pred).all();outputs.append(pred)
        forecasts=np.concatenate(outputs);saved[group]=forecasts
        allrows+=score(label,step,contexts,forecasts)
        if label=='865_150000' and group.startswith('clean_'):
            color=group.removeprefix('clean_');condition=next(c['condition'] for c in old['plan'] if c['color']==color)
            with np.load(prior/f'condition_{condition:03d}_actions.npz') as earlier:
                delta=float(np.abs(forecasts-earlier['BASELINE']).max())
                native_dtype_difference=max(native_dtype_difference or 0,delta)
        logging.info('%s %s complete',label,group)
    if label=='865_150000':
        sys.path.insert(0,str(ROOT/'project/scripts/train'))
        from train_smolvla_pcgrad_pilot import configure_policy
        configure_policy(policy);policy.eval()
        contexts=groups['clean_Red'];matched=[]
        for begin in range(0,len(contexts),32):
            current=contexts[begin:begin+32]
            batch=prepare_torch_batch([cache[(c['source'],c['index'])] for c in current],processor,torch.device('cuda'))
            noise=torch.stack([torch.randn(50,32,generator=torch.Generator().manual_seed(c['seed'])) for c in current]).cuda();policy.reset()
            with torch.inference_mode():matched.append(postprocessor(policy.predict_action_chunk(batch,noise=noise)).cpu().numpy())
        matched=np.concatenate(matched)
        with np.load(prior/'condition_000_actions.npz') as earlier:
            baseline_difference=float(np.abs(matched-earlier['BASELINE']).max())
            assert np.allclose(matched,earlier['BASELINE'],atol=1e-4,rtol=0),baseline_difference
        logging.info('MatchedFP32 control max difference: %s; native-precision difference: %s',baseline_difference,native_dtype_difference)
    np.savez_compressed(out/f'{label}_actions.npz',**saved)
    pd.DataFrame(allrows).to_csv(out/'episode_scores.csv',index=False)
    del policy,processor,postprocessor,batch,noise,outputs,forecasts,saved;gc.collect();torch.cuda.empty_cache()

frame=pd.DataFrame(allrows);metrics=['positive_slot_mm','signed_slot_mm','peak_positive_slot_mm','planar_rmse_mm','slot_ge10','slot_ge20','slot_ge10_3frames']
episode=frame.groupby(['model','additional_steps','source','task','protocol','episode','color'],as_index=False)[metrics].mean()
summary=episode.groupby(['model','additional_steps','source','task','protocol','color'],as_index=False)[metrics].mean()
summary.to_csv(out/'summary_by_color.csv',index=False)
macro=summary.groupby(['model','additional_steps','source','task','protocol'],as_index=False)[metrics].mean()
macro.to_csv(out/'summary_macro.csv',index=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
for ax,source,task,metric,protocol in [(axes[0],'clean','Task2','positive_slot_mm','full_descent_refresh'),(axes[1],'Task2_later_branch','Task2','positive_slot_mm','full_descent_refresh'),(axes[2],'Task1_branch','Task1','planar_rmse_mm','release_chunk')]:
    for color in COLORS:
        part=summary[(summary.source==source)&(summary.task==task)&(summary.protocol==protocol)&(summary.color==color)].sort_values('additional_steps')
        ax.plot(part.additional_steps/1000,part[metric],marker='o',label=color)
    ax.set_title(source+': '+metric);ax.set_xlabel('Additional training steps(k);0=575 parent');ax.set_ylabel('mm');ax.grid(alpha=.2)
axes[0].legend(fontsize=8);fig.suptitle('Exact865 lineage: fixed recorded inputs; no closed-loop robot evaluation')
fig.savefig(out/'history_comparison.png',dpi=160);fig.savefig(out/'history_comparison.pdf');plt.close(fig)
(out/'validation.json').write_text(json.dumps(dict(checkpoints_from_exact_WB_run='z3vv2w8b',local_final_matches_WB150k=True,
    matched_FP32_old865_prediction_max_difference_deg=baseline_difference,native_vs_previous_FP32_max_difference_deg=native_dtype_difference,all_predictions_finite=True,all_dense_frames_covered_once=True,
    no_training_updates=True,models=len(models)),indent=2)+'\n')
(out/'COMPLETE').write_text('Exact865 coarse historical inference comparison complete.\n')
print(macro.round(6).to_string(index=False))
