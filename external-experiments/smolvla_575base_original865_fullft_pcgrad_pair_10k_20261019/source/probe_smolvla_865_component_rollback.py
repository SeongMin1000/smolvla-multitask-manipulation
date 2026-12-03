#!/usr/bin/env python3
"""Matched component transplantation between575 and865; no optimization.

All candidates use865 config, processors and stored per-tensor dtypes. Whole
component transplants probe checkpoint sensitivity, not a task-specific gradient
cause or independently deployable policy. Reciprocal interventions expose some
coadaptation and compatibility failures rather than treating every rollback gain
as evidence that the component was historically harmful.
"""

import argparse
import gc
import hashlib
import json
import logging
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from safetensors import safe_open
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze_smolvla_gradient_conflict import prepare_torch_batch,resolve_local_path
from analyze_smolvla_transport_direction import table,COLORS
from analyze_smolvla_descent_slot_direction import URDFFK
from diagnose_smolvla_task1_slot_interference import slot_error_metrics
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from evaluate_smolvla_task1_retention import CLEAN_ID,BRANCH_ID
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

ROOT=Path(__file__).resolve().parents[3]
PRIOR=ROOT/'var/research/865_history_probe_20261017'
GEOMETRY=ROOT/'outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation'
METRICS=['positive_slot_mm','signed_slot_mm','peak_positive_slot_mm','planar_rmse_mm',
         'slot_ge10','slot_ge20','slot_ge10_3frames','excess_slotward_motion_mm']
COMPONENTS=['VISION','VLM','EXPERT','STATE','ACTION_OUT','ACTION_INPUT_TIME']


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write(path,obj):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(obj,indent=2)+'\n');temporary.replace(path)


def component(name):
    if '.vision_model.' in name:return 'VISION'
    if '.vlm.' in name:return 'VLM'
    if '.lm_expert.' in name:return 'EXPERT'
    if name.startswith('model.state_proj.'):return 'STATE'
    if name.startswith('model.action_out_proj.'):return 'ACTION_OUT'
    if name.startswith(('model.action_in_proj.','model.action_time_mlp_in.','model.action_time_mlp_out.')):return 'ACTION_INPUT_TIME'
    raise ValueError(f'Unclassified checkpoint tensor:{name}')


def case_plan():
    result=[dict(label='BASE865',background='865',replace=[]),dict(label='ALL575',background='575',replace=[])]
    result += [dict(label='ROLLBACK_'+c,background='865',replace=[c]) for c in COMPONENTS]
    result += [dict(label='ROLLBACK_PERCEPTION',background='865',replace=['VISION','VLM']),
               dict(label='ROLLBACK_ACTION_STACK',background='865',replace=['EXPERT','STATE','ACTION_OUT','ACTION_INPUT_TIME'])]
    result += [dict(label='INSERT_'+c,background='575',replace=[c]) for c in COMPONENTS]
    return result


def score(label,groups,forecasts,parts,fk,plane,slots):
    grouped={}
    for group,contexts in groups.items():
        for c,pred in zip(contexts,forecasts[group],strict=True):
            offset=c['release_frame']-c['frame']
            start=max(0,offset-14) if c['protocol']=='release_chunk' else 0
            stop=offset+1 if c['protocol']=='release_chunk' else c['horizon']
            truth=parts[c['source']][c['episode']]
            error=(fk.points(pred[start:stop])-fk.points(truth[c['frame']+start:c['frame']+stop]))@plane*1000
            if c['task']=='Task2':
                source='clean' if c['source']=='clean' else 'branch'
                direction=plane@(slots[(source,c['color'])]-fk.points(truth[c['release_frame']]))
                assert np.linalg.norm(direction)>.005
                direction/=np.linalg.norm(direction)
            else:direction=np.full(3,np.nan)
            key=c['source'],c['task'],c['protocol'],c['episode'],c['color'],c['noise_draw']
            grouped.setdefault(key,[]).append((c['frame']+start,error,direction,c))
    rows=[]
    for (source,task,protocol,episode,color,draw),values in grouped.items():
        values.sort(key=lambda v:v[0]);error=np.concatenate([v[1] for v in values])
        if protocol=='full_descent_refresh':
            frames=np.concatenate([np.arange(v[0],v[0]+len(v[1])) for v in values])
            assert np.array_equal(frames,np.arange(values[0][3]['start_frame'],values[0][3]['release_frame']+1))
        metrics=slot_error_metrics(error,values[0][2])
        if task=='Task1':metrics={k:(v if k=='planar_rmse_mm' else np.nan) for k,v in metrics.items()}
        rows.append(dict(model=label,source=source,task=task,protocol=protocol,episode=episode,color=color,noise_draw=draw,**metrics))
    return rows


def summarize(out,rows,cases):
    frame=pd.DataFrame(rows);frame.to_csv(out/'episode_noise_scores.csv',index=False)
    episode=frame.groupby(['model','source','task','protocol','episode','color'],as_index=False)[METRICS].mean()
    episode.to_csv(out/'episode_scores.csv',index=False)
    summary=episode.groupby(['model','source','task','protocol','color'],as_index=False)[METRICS].mean()
    summary.to_csv(out/'summary_by_color.csv',index=False)
    macro=summary.groupby(['model','source','task','protocol'],as_index=False)[METRICS].mean()
    macro.to_csv(out/'summary_macro.csv',index=False)
    changes=[]
    for case in cases:
        reference='BASE865' if case['background']=='865' else 'ALL575'
        if case['label']==reference:continue
        a=episode[episode.model==case['label']].merge(episode[episode.model==reference],on=['source','task','protocol','episode','color'],suffixes=('_new','_ref'),validate='one_to_one')
        for row in a.to_dict('records'):
            changes.append(dict(model=case['label'],reference=reference,**{k:row[k] for k in ['source','task','protocol','episode','color']},**{k:row[k+'_new']-row[k+'_ref'] for k in METRICS}))
    change=pd.DataFrame(changes);change.to_csv(out/'paired_episode_changes.csv',index=False)
    change.groupby(['model','reference','source','task','protocol','color'],as_index=False)[METRICS].mean().to_csv(out/'paired_by_color.csv',index=False)
    key=[]
    for case in cases:
        label=case['label'];current=summary[summary.model==label]
        row=dict(model=label,background=case['background'],replaced=','.join(case['replace']))
        for source,prefix in [('clean','Clean'),('Task2_later_branch','Later')]:
            t2=current[(current.source==source)&(current.task=='Task2')&(current.protocol=='full_descent_refresh')].set_index('color')
            for color in COLORS:row[prefix+'_'+color+'_slot_mm']=float(t2.loc[color,'positive_slot_mm'])
            for metric in ['positive_slot_mm','planar_rmse_mm','peak_positive_slot_mm']:
                row[prefix+'_RG_'+metric]=float(t2.loc[['Red','Green'],metric].mean())
                row[prefix+'_ALL_'+metric]=float(t2[metric].mean())
        t1=current[(current.source=='Task1_branch')&(current.task=='Task1')&(current.protocol=='release_chunk')]
        row['Task1_branch_planar_rmse_mm']=float(t1.planar_rmse_mm.mean())
        key.append(row)
    key=pd.DataFrame(key);key.to_csv(out/'key_results.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(18,7),constrained_layout=True)
    for ax,metric,title in [(axes[0],'Clean_RG_positive_slot_mm','OriginalClean Task2 Red/Green slot error'),(axes[1],'Later_RG_positive_slot_mm','LaterTask2 Red/Green slot error'),(axes[2],'Task1_branch_planar_rmse_mm','AdditionalTask1 planar RMSE')]:
        ax.barh(np.arange(len(key)),key[metric],color=['#555555' if m=='BASE865' else '#bbbbbb' if m=='ALL575' else '#377eb8' if m.startswith('ROLLBACK') else '#e08214' for m in key.model])
        ax.set_yticks(np.arange(len(key)),key.model,fontsize=8);ax.invert_yaxis();ax.set_title(title,fontsize=10);ax.set_xlabel('mm; lower is closer to demonstration');ax.grid(axis='x',alpha=.2)
    fig.suptitle('Matched component transplant: fixed865 input processing/dtypes; hybrids are not trained policies')
    fig.savefig(out/'component_comparison.png',dpi=160);fig.savefig(out/'component_comparison.pdf');plt.close(fig)
    return key


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',force=True)
    handler=logging.FileHandler(out/'run.log');logging.getLogger().addHandler(handler)
    torch.set_num_threads(8)
    prior=json.loads((PRIOR/'manifest.json').read_text());groups=prior['groups'];cases=case_plan()
    parent=Path(prior['models'][0]['path']);base=Path(prior['models'][-1]['path'])
    with safe_open(base/'model.safetensors',framework='pt',device='cpu') as old,safe_open(parent/'model.safetensors',framework='pt',device='cpu') as young:
        names=list(old.keys());assert set(names)==set(young.keys())
        partition={c:[n for n in names if component(n)==c] for c in COMPONENTS}
        assert sum(map(len,partition.values()))==len(names)==500
        assert {c:len(v) for c,v in partition.items()}==dict(VISION=197,VLM=148,EXPERT=145,STATE=2,ACTION_OUT=2,ACTION_INPUT_TIME=6)
    manifest=dict(parent=str(parent),base=str(base),parent_sha256=digest(parent/'model.safetensors'),base_sha256=digest(base/'model.safetensors'),
        source_sha256=digest(__file__),prior_manifest=str(PRIOR/'manifest.json'),prior_manifest_sha256=digest(PRIOR/'manifest.json'),
        cases=cases,partition=partition,groups=groups,
        intervention='Only listed in-memory parameter values are transplanted; config/processors and all per-tensor dtypes fixed to865. Every candidate restarts from its declared full background.',
        main='OriginalClean Task2 whole descent positive slotward error with total planar error; same metrics on laterTask2 are secondary.',
        retention='AdditionalTask1 release-window planar RMSE, all five colors; also retain originalClean Task1 metrics.',
        interpretation='Rollback and reciprocal insertion probe component sensitivity and coadaptation. Do not infer that Task1 gradients caused historical bias or that a hybrid is a deployable improvement.',
        limitations=prior['limitations']+['Cross-checkpoint component interfaces may be coadapted; a swap can break function without localizing a task-specific conflict.',
            'OriginalClean Task2 has4 physical probe episodes; laterTask2 andTask1 branch have5 per color. No new independent physical observations or generalization test.',
            'No optimizer updates, full training, uploads, or physical rollout.'])
    write(out/'manifest.json',manifest);(out/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    logging.info('Plan:%d cases; tensors/component:%s; total contexts:%d',len(cases),{c:len(v) for c,v in partition.items()},sum(map(len,groups.values())))
    if args.plan_only:return
    link=ROOT/'var/research/865_component_rollback_20261017'
    assert not link.exists();link.symlink_to(out,target_is_directory=True)
    source_ids={'clean':CLEAN_ID,'Task1_branch':BRANCH_ID,'Task2_later_branch':'eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged'}
    roots={s:(Path(identifier) if s=='clean' else resolve_local_path(identifier)) for s,identifier in source_ids.items()}
    parts={}
    datasets={s:LeRobotDataset(identifier,root=roots[s],return_uint8=True) for s,identifier in source_ids.items()}
    for source,root in roots.items():
        raw=table(root);wanted={c['episode'] for contexts in groups.values() for c in contexts if c['source']==source}
        parts[source]={int(ep):np.stack(p.sort_values('frame_index').action) for ep,p in raw[raw.episode_index.isin(wanted)].groupby('episode_index')}
    cache={}
    for group,contexts in groups.items():
        for c in contexts:
            k=c['source'],c['index']
            if k not in cache:
                sample=datasets[k[0]][k[1]]
                assert int(sample['episode_index'])==c['episode'] and int(sample['frame_index'])==c['frame']
                sample.pop('action',None);cache[k]=sample
        logging.info('Prepared %s:%d contexts',group,len(contexts))
    meta=json.loads((GEOMETRY/'validation.json').read_text());fk=URDFFK(meta['urdf']);fk.validate()
    normal=np.asarray(meta['table_plane_normal']);plane=np.eye(3)-np.outer(normal,normal)
    slotframe=pd.read_csv(GEOMETRY/'task1_slot_references.csv')
    slots={(r.source,r.color):np.array([r.x_m,r.y_m,r.z_m]) for r in slotframe.itertuples() if r.tcp_local_z_offset_m==0}
    policy=load_policy_preserving_checkpoint_dtype(base,'cuda');policy.requires_grad_(False)
    params=dict(policy.named_parameters());assert set(params)==set(names),(set(names)-set(params),set(params)-set(names))
    original={n:p.detach().cpu().clone() for n,p in params.items()}
    parent_values={};rounding=0
    with safe_open(parent/'model.safetensors',framework='pt',device='cpu') as saved:
        for name,p in params.items():
            x=saved.get_tensor(name);y=x.to(dtype=p.dtype)
            rounding+=int((x.float()!=y.float()).sum());parent_values[name]=y
    manifest['parent_elements_rounded_when_cast_to865_dtype']=rounding
    manifest['dtype_counts']={t:sum(str(p.dtype)==t for p in params.values()) for t in sorted({str(p.dtype) for p in params.values()})}
    write(out/'manifest.json',manifest)
    processor,postprocessor=make_pre_post_processors(policy_cfg=policy.config,pretrained_path=base)

    def apply(case):
        before=original if case['background']=='865' else parent_values
        other=parent_values if case['background']=='865' else original
        selected=set(case['replace'])
        with torch.no_grad():
            for n,p in params.items():p.copy_(other[n] if component(n) in selected else before[n])
        policy.reset()
        # Exact checks cover both transplanted and untouched components.
        assert all(torch.equal(p.detach().cpu(),other[n] if component(n) in selected else before[n]) for n,p in params.items())

    def infer(contexts):
        outputs=[]
        for begin in range(0,len(contexts),32):
            current=contexts[begin:begin+32]
            batch=prepare_torch_batch([cache[(c['source'],c['index'])] for c in current],processor,torch.device('cuda'))
            noise=torch.stack([torch.randn(50,32,generator=torch.Generator().manual_seed(c['seed'])) for c in current]).cuda()
            policy.reset()
            with torch.inference_mode():pred=postprocessor(policy.predict_action_chunk(batch,noise=noise)).cpu().numpy()
            assert np.isfinite(pred).all();outputs.append(pred)
        return np.concatenate(outputs)

    rows=[];baseline_first=None;baseline_difference=0.;restore_difference=0.;started=time.monotonic()
    for i,case in enumerate(cases):
        apply(case);forecasts={}
        for group,contexts in groups.items():
            forecasts[group]=infer(contexts)
            if case['label']=='BASE865':
                with np.load(PRIOR/'865_150000_actions.npz') as earlier:
                    difference=float(np.abs(forecasts[group]-earlier[group]).max())
                    assert np.allclose(forecasts[group],earlier[group],rtol=0,atol=1e-4),(group,difference)
                    baseline_difference=max(baseline_difference,difference)
        np.savez_compressed(out/(case['label']+'_actions.npz'),**forecasts)
        rows.extend(score(case['label'],groups,forecasts,parts,fk,plane,slots))
        if baseline_first is None:baseline_first=forecasts['clean_Red'][:32].copy()
        apply(cases[0]);probe=infer(groups['clean_Red'][:32])
        difference=float(np.abs(probe-baseline_first).max());restore_difference=max(restore_difference,difference)
        assert np.allclose(probe,baseline_first,rtol=0,atol=1e-4),difference
        pd.DataFrame(rows).to_csv(out/'episode_noise_scores.csv',index=False)
        write(out/'status.json',dict(completed=i+1,total=len(cases),case=case['label'],elapsed_seconds=time.monotonic()-started))
        logging.info('%d/%d %s complete; elapsed%.1fs; restored_forecast_difference%.6g',i+1,len(cases),case['label'],time.monotonic()-started,difference)
        del forecasts;gc.collect()
    key=summarize(out,rows,cases)
    assert digest(parent/'model.safetensors')==manifest['parent_sha256']
    assert digest(base/'model.safetensors')==manifest['base_sha256']
    write(out/'validation.json',dict(source_checkpoints_unchanged=True,partition_exactly_covers500_tensors=True,
        every_candidate_expected_and_untouched_weights_checked_exactly=True,parameters_restored_after_every_candidate=True,
        baseline_max_difference_deg=baseline_difference,restored_max_difference_deg=restore_difference,
        parent_value_rounding_elements=rounding,all_forecasts_finite=True,all_dense_frames_covered_once=True,
        fixed865_config_processors_and_dtypes=True,cases=len(cases),no_optimization=True))
    (out/'COMPLETE').write_text('Component rollback and reciprocal insertion diagnostic complete; not a deployable model.\n')
    print(key[['model','Clean_RG_positive_slot_mm','Later_RG_positive_slot_mm','Later_RG_planar_rmse_mm','Task1_branch_planar_rmse_mm']].round(6).to_string(index=False))


if __name__=='__main__':main()
