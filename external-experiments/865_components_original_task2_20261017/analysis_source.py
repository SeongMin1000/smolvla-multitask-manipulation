"""Replicate component effects on recovered ORIGINAL865 Task2 recordings."""
import gc
import json
import logging
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from safetensors import safe_open
import torch

ROOT=Path('/home/eslab/lerobot');sys.path.insert(0,str(ROOT/'project/scripts/tools'))
from probe_smolvla_865_component_rollback import component,score,digest,METRICS
from analyze_smolvla_transport_direction import table,COLORS,JOINTS,release_frame
from analyze_smolvla_gradient_conflict import prepare_torch_batch
from analyze_smolvla_descent_slot_direction import URDFFK
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

initial=ROOT/'var/research/865_component_rollback_20261017';assert (initial/'COMPLETE').exists()
out=Path('/mnt/sda1/lerobot_experiments/865_components_original_task2_20261017');out.mkdir(exist_ok=False)
(ROOT/'var/research/865_components_original_task2_20261017').symlink_to(out,target_is_directory=True)
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',force=True);logging.getLogger().addHandler(logging.FileHandler(out/'run.log'))
torch.set_num_threads(8)
original=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017')
base_manifest=json.loads((initial/'manifest.json').read_text());parent=Path(base_manifest['parent']);base=Path(base_manifest['base'])
cases=[c for c in base_manifest['cases'] if c['label'] in ['BASE865','ALL575','ROLLBACK_VISION','ROLLBACK_VLM','ROLLBACK_EXPERT','ROLLBACK_STATE','ROLLBACK_ACTION_OUT','ROLLBACK_ACTION_INPUT_TIME','INSERT_VISION','INSERT_VLM']]
assert len(cases)==10
assert digest(original/'meta/episodes/chunk-000/file-000.parquet')==digest(ROOT/'outputs/dataset_provenance_865_127_20261014/file-000.parquet')
raw=table(original);raw=raw[(raw.episode_index>=745)&(raw.episode_index<865)]
assert raw.episode_index.nunique()==120 and len(raw)==21552 and set(raw.task_index)=={1}
parts={int(ep):p.sort_values('frame_index') for ep,p in raw.groupby('episode_index')}
ranges={'Red':(745,784),'Yellow':(785,804),'Wood':(805,824),'Green':(825,844),'Blue':(845,864)}
runtime=json.loads(subprocess.check_output(['git','show','71c125aa3:project/config/runtime.json']))
hover=np.array([runtime['poses']['stack_hover'][k] for k in JOINTS]);observe=np.array([runtime['poses']['observe'][k] for k in JOINTS])
geo=ROOT/'outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation'
meta=json.loads((geo/'validation.json').read_text());fk=URDFFK(meta['urdf']);normal=np.asarray(meta['table_plane_normal']);plane=np.eye(3)-np.outer(normal,normal)
sf=pd.read_csv(geo/'task1_slot_references.csv');slots={(r.source,r.color):np.array([r.x_m,r.y_m,r.z_m]) for r in sf.itertuples() if r.tcp_local_z_offset_m==0}
segments=[];excluded=[]
for color,(lo,hi) in ranges.items():
    for ep in range(lo,hi+1):
        a=np.stack(parts[ep].action);release=release_frame(a,5,len(a),observe)
        assert release is not None,(ep,'no opening')
        dist=np.sqrt(np.mean((a[5:release+1,:5]-hover)**2,axis=1));first=5+int(np.argmin(dist));minimum=float(dist.min())
        assert minimum<.1,(ep,minimum)
        d=np.sqrt(np.mean((a[first:release+1,:5]-hover)**2,axis=1))
        departure=next((i for i in range(1,len(d)-2) if (d[i:i+3]>.5).all()),None)
        if departure is None:excluded.append(dict(episode=ep,color=color,reason='No sustained hover departure'));continue
        start=first+departure-1
        if release-start<14:excluded.append(dict(episode=ep,color=color,reason='Short descent'));continue
        if np.linalg.norm(plane@(slots[('branch',color)]-fk.points(a[release])))<=.005:excluded.append(dict(episode=ep,color=color,reason='Direction undefined within5mm'));continue
        segments.append(dict(source='Original865_Task2',task='Task2',episode=ep,color=color,start_frame=start,release_frame=release,hover_exact_rmse=minimum))
selected=[]
for ci,color in enumerate(COLORS):
    pool=[s for s in segments if s['color']==color];assert len(pool)>=5
    rng=np.random.default_rng(20261018+ci);chosen=sorted(rng.choice([s['episode'] for s in pool],5,replace=False).tolist())
    selected += [s for s in pool if s['episode'] in chosen]
offset=int(raw['index'].min());assert offset==960684
contexts=[]
for s in selected:
    for frame in range(s['start_frame'],s['release_frame']+1,5):
        global_index=int(parts[s['episode']].iloc[frame]['index'])
        contexts.append(dict(s,protocol='full_descent_refresh',frame=frame,index=global_index-offset,global_index=global_index,
            horizon=min(5,s['release_frame']-frame+1),noise_draw=0,seed=5100000+len(contexts)))
    frame=max(s['start_frame'],s['release_frame']-47);global_index=int(parts[s['episode']].iloc[frame]['index'])
    for draw in range(2):contexts.append(dict(s,protocol='release_chunk',frame=frame,index=global_index-offset,global_index=global_index,horizon=50,noise_draw=draw,seed=5100000+len(contexts)))
groups={'original_Task2':contexts}
manifest=dict(base=str(base),parent=str(parent),data_root=str(original),data_revision=json.loads((original/'recovery_provenance.json').read_text())['revision'],
    color_ranges=ranges,color_evidence='Yellow/Blue boundaries verified by exact old/current trajectory matching; reference images verify Red/Yellow/Wood/Green/Blue order.',
    selected_segments=selected,excluded=excluded,contexts=contexts,cases=cases,source_sha256=digest(__file__),
    scope='Only original865 Task2 episodes745:865; all historical hover targets; no later corrected recordings.',
    selection='Five eligible episodes per color sampled before prediction using fixed independent seeds; all six coarse rollback components tested. Vision/VLM reciprocal insertions selected after previous screen; exploratory.',
    limitations=['Recorded training-domain observations; no unseen or physical success evaluation.','Module swaps test sensitivity/coadaptation, not historicalTask1-specific gradient causality.','Five physical episodes per color, one training lineage.'])
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(out/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
pd.DataFrame(segments).to_csv(out/'all_original_segments.csv',index=False)
ds=LeRobotDataset('eslab1234/multitask_5blocks_v3_865ep_trimmed_merged',root=original,episodes=list(range(745,865)),return_uint8=True)
cache={}
for c in contexts:
    if c['index'] not in cache:
        sample=ds[c['index']];assert int(sample['episode_index'])==c['episode'] and int(sample['frame_index'])==c['frame'] and int(sample['index'])==c['global_index']
        sample.pop('action',None);cache[c['index']]=sample
logging.info('Prepared%d original contexts across%d physical episodes',len(contexts),len(selected))
policy=load_policy_preserving_checkpoint_dtype(base,'cuda');policy.requires_grad_(False);params=dict(policy.named_parameters())
processor,postprocessor=make_pre_post_processors(policy_cfg=policy.config,pretrained_path=base)
native={n:p.detach().cpu().clone() for n,p in params.items()};parent_values={}
with safe_open(parent/'model.safetensors',framework='pt',device='cpu') as saved:
    for n,p in params.items():
        x=saved.get_tensor(n);y=x.to(dtype=p.dtype);assert torch.equal(x.float(),y.float());parent_values[n]=y
def apply(case):
    background=native if case['background']=='865' else parent_values;other=parent_values if case['background']=='865' else native
    with torch.no_grad():
        for n,p in params.items():p.copy_(other[n] if component(n) in case['replace'] else background[n])
    assert all(torch.equal(p.detach().cpu(),other[n] if component(n) in case['replace'] else background[n]) for n,p in params.items());policy.reset()
def infer(current_contexts):
    outputs=[]
    for first in range(0,len(current_contexts),32):
        current=current_contexts[first:first+32];batch=prepare_torch_batch([cache[c['index']] for c in current],processor,torch.device('cuda'))
        noise=torch.stack([torch.randn(50,32,generator=torch.Generator().manual_seed(c['seed'])) for c in current]).cuda();policy.reset()
        with torch.inference_mode():pred=postprocessor(policy.predict_action_chunk(batch,noise=noise)).cpu().numpy()
        assert np.isfinite(pred).all();outputs.append(pred)
    return np.concatenate(outputs)
rows=[];baseline=None;start=time.monotonic();restore_difference=0.
for i,case in enumerate(cases):
    apply(case);pred=infer(contexts);np.save(out/(case['label']+'_actions.npy'),pred)
    rows += score(case['label'],groups,{'original_Task2':pred},{'Original865_Task2':{ep:np.stack(p.action) for ep,p in parts.items()}},fk,plane,slots)
    if baseline is None:baseline=pred[:32].copy()
    apply(cases[0]);check=infer(contexts[:32]);difference=float(np.abs(check-baseline).max());assert difference<=1e-4;restore_difference=max(restore_difference,difference)
    pd.DataFrame(rows).to_csv(out/'episode_noise_scores.csv',index=False)
    (out/'status.json').write_text(json.dumps(dict(completed=i+1,total=len(cases),case=case['label'],elapsed_seconds=time.monotonic()-start),indent=2)+'\n')
    logging.info('%d/%d %s complete; elapsed%.1fs',i+1,len(cases),case['label'],time.monotonic()-start)
    gc.collect()
frame=pd.DataFrame(rows);episode=frame.groupby(['model','source','task','protocol','episode','color'],as_index=False)[METRICS].mean();episode.to_csv(out/'episode_scores.csv',index=False)
summary=episode.groupby(['model','protocol','color'],as_index=False)[METRICS].mean();summary.to_csv(out/'summary_by_color.csv',index=False)
summary.groupby(['model','protocol'],as_index=False)[METRICS].mean().to_csv(out/'summary_macro.csv',index=False)
validation=dict(all_parameter_groups_checked_exactly=True,restored_forecast_max_difference_deg=restore_difference,original_metadata_matches_prior=True,episodes=25,
    original_hover_targets_only=True,all_dense_frames_covered_once=True,all_forecasts_finite=True,fixed865_input_processing_and_dtypes=True,no_training=True)
assert digest(base/'model.safetensors')==base_manifest['base_sha256'];assert digest(parent/'model.safetensors')==base_manifest['parent_sha256']
validation['source_checkpoint_files_unchanged']=True
(out/'validation.json').write_text(json.dumps(validation,indent=2)+'\n');(out/'COMPLETE').write_text('Original865 Task2 component replication complete.\n')
print(summary[summary.protocol=='full_descent_refresh'][['model','color','positive_slot_mm','planar_rmse_mm']].round(6).to_string(index=False))
