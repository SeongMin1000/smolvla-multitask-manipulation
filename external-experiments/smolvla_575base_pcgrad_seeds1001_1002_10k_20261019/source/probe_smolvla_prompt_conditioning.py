#!/usr/bin/env python3
"""Swap only natural-language instructions on fixed recorded observations.

Measures Cartesian instruction response separately from Task2 target error.
Task1 instructions on Task2 scenes are counterfactual, potentially out of
distribution: responsiveness is not Task1 success or proof of interference.
No optimization, physical control, contact simulation, or external upload.
"""

import argparse
import collections
import gc
import hashlib
import json
import logging
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT=Path('/home/eslab/lerobot')
sys.path.insert(0,str(ROOT/'project/scripts/tools'))
from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_gradient_conflict import prepare_torch_batch,resolve_local_path
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

PAIR=ROOT/'outputs/train/smolvla_575base_original865_fullft_pcgrad_pair_10k_20261019'
GEOMETRY=ROOT/'outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation'
METRICS=['prompt_shift_toward_slot_mm','prompt_response_rms_mm','task2_positive_slot_mm',
    'task1_positive_slot_mm','task2_planar_rmse_mm','task1_distance_to_slot_mm',
    'task2_distance_to_slot_mm','task2_closer_to_slot_than_demo_fraction',
    'task2_slot_ge10_3frames','task1_slot_ge10_3frames']


def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def tensor_fingerprint(values):
    h=hashlib.blake2b(digest_size=16)
    for x in values:
        h.update(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def sustained(values):
    run=0
    for value in values:
        run=run+1 if value>=10 else 0
        if run>=3:return 1.
    return 0.


def metrics(p1,p2,truth,slot,axis):
    """All inputs projected to the table plane, in millimeters."""
    e1,e2=p1-truth,p2-truth
    a1,a2=e1@axis,e2@axis
    return dict(prompt_shift_toward_slot_mm=float(((p1-p2)@axis).mean()),
        prompt_response_rms_mm=float(np.sqrt(np.square(p1-p2).sum(1).mean())),
        task2_positive_slot_mm=float(np.maximum(a2,0).mean()),
        task1_positive_slot_mm=float(np.maximum(a1,0).mean()),
        task2_planar_rmse_mm=float(np.sqrt(np.square(e2).sum(1).mean())),
        task1_distance_to_slot_mm=float(np.linalg.norm(p1-slot,axis=1).mean()),
        task2_distance_to_slot_mm=float(np.linalg.norm(p2-slot,axis=1).mean()),
        task2_closer_to_slot_than_demo_fraction=float((np.linalg.norm(p2-slot,axis=1)<np.linalg.norm(e2,axis=1)).mean()),
        task2_slot_ge10_3frames=sustained(a2),task1_slot_ge10_3frames=sustained(a1))


def self_test():
    gt=np.zeros((4,3));slot=np.array([40.,0.,0.]);axis=np.array([1.,0.,0.])
    right=np.tile(slot,(4,1))
    m=metrics(right,gt,gt,slot,axis)
    assert m['prompt_shift_toward_slot_mm']==40 and m['task2_positive_slot_mm']==0
    assert m['task1_distance_to_slot_mm']==0 and m['task1_slot_ge10_3frames']==1
    assert metrics(gt,right,gt,slot,axis)['prompt_shift_toward_slot_mm']==-40
    vertical=np.tile([0.,30.,0.],(4,1))
    m=metrics(vertical,gt,gt,slot,axis)
    assert m['prompt_shift_toward_slot_mm']==0 and m['prompt_response_rms_mm']==30
    assert sustained([0,10,10,9,10])==0 and sustained([0,10,10,10])==1
    print('PASS: direction sign, orthogonal response, identity target and sustained threshold')


def models():
    h=Path('/home/eslab/.cache/huggingface/hub')
    return dict(BASE575=ROOT/'outputs/train/smolvla_multitask_5blocks_v3_575ep_fullft_b16_300k/checkpoints/285000/pretrained_model',
        BASE865=h/'models--eslab1234--smolvla_multitask_5blocks_v3_865ep_trimmed_from575_285k_fullft_lr1e5_150k/snapshots/eb236b515e2cc0e1e8d479d455aa733ec9eaaca9',
        BASE822=h/'models--eslab1234--smolvla_multitask_5blocks_v3_822ep_from865_expertonly_b32_lr5e6_50k/snapshots/e264e0377f624932b8cf43679cc2afd278dfc2bf',
        OFF10K=PAIR/'OFF/checkpoints/010000/pretrained_model',
        ON10K=PAIR/'GLOBAL/checkpoints/010000/pretrained_model')


def summarize(out,rows):
    frame=pd.DataFrame(rows);frame.to_csv(out/'episode_noise_scores.csv',index=False)
    episode=frame.groupby(['precision','model','source','observed_task','protocol','episode','color'],as_index=False)[METRICS].mean()
    episode.to_csv(out/'episode_scores.csv',index=False)
    colors=episode.groupby(['precision','model','source','observed_task','protocol','color'],as_index=False)[METRICS].mean()
    colors.to_csv(out/'summary_by_color.csv',index=False)
    colors.groupby(['precision','model','source','observed_task','protocol'],as_index=False)[METRICS].mean().to_csv(out/'summary_macro.csv',index=False)
    return episode,colors


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--precision',nargs='+',choices=['fp32_bf16','native'],default=['fp32_bf16','native'])
    args=parser.parse_args()
    if args.self_test:self_test();return
    if args.output_dir is None:parser.error('--output-dir is required')
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',force=True)
    logging.getLogger().addHandler(logging.FileHandler(out/'run.log'))
    write(out/'status.json',dict(state='preparing_fixed_inputs',completed=0,total=5*len(args.precision)))
    torch.set_num_threads(8)
    historical=json.loads((PAIR/'experiment_manifest.json').read_text())
    groups=json.loads((PAIR/'evaluation/fixed_evaluation_plan.json').read_text())['groups']
    contexts=[c for g in groups.values() for c in g]
    original=Path(historical['data_root'])
    later_id='eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged'
    later_root=resolve_local_path(later_id)
    roots=dict(original=original,later=later_root)
    identifiers=dict(original=historical['dataset'],later=later_id)
    ds={s:LeRobotDataset(identifiers[s],root=r,return_uint8=True) for s,r in roots.items()}
    tasks=pd.read_parquet(original/'meta/tasks.parquet')
    prompts={f'Task{int(row.task_index)+1}':str(text) for text,row in tasks.iterrows()}
    assert set(prompts)=={'Task1','Task2'} and prompts['Task1']!=prompts['Task2']
    requested={'original':set(),'later':set()}
    for c in contexts:requested[c['dataset']].add(c['episode']+(625 if c['source']=='Task1_branch' else 0))
    actions={}
    for source,root in roots.items():
        tables=[]
        for p in sorted(root.glob('data/**/*.parquet')):
            f=pd.read_parquet(p,columns=['episode_index','frame_index','action'])
            f=f[f.episode_index.isin(requested[source])]
            if len(f):tables.append(f)
        raw=pd.concat(tables,ignore_index=True)
        actions[source]={int(ep):np.stack(v.sort_values('frame_index').action) for ep,v in raw.groupby('episode_index')}
    cache={}
    for c in contexts:
        key=c['dataset'],c['load_index']
        if key not in cache:
            sample=ds[c['dataset']][c['load_index']]
            expected=c['episode']+(625 if c['source']=='Task1_branch' else 0)
            assert int(sample['episode_index'])==expected and int(sample['frame_index'])==c['frame']
            assert sample['task']==prompts[c['task']]
            assert np.allclose(sample['action'].numpy(),actions[c['dataset']][expected][c['frame']],atol=1e-5)
            sample.pop('action',None);cache[key]=sample
    del ds
    geo=json.loads((GEOMETRY/'validation.json').read_text());fk=URDFFK(geo['urdf']);fk_validation=fk.validate()
    normal=np.array(geo['table_plane_normal']);plane=np.eye(3)-np.outer(normal,normal)
    table=pd.read_csv(GEOMETRY/'task1_slot_references.csv')
    slots={(r.source,r.color):np.array([r.x_m,r.y_m,r.z_m]) for r in table.itertuples() if r.tcp_local_z_offset_m==0}
    selected_models=models()
    manifest=dict(argv=sys.argv,models={k:str(v) for k,v in selected_models.items()},
        model_sha256={k:sha(v/'model.safetensors') for k,v in selected_models.items()},
        source_sha256=sha(__file__),prompts=prompts,groups=groups,precision_conditions=args.precision,
        inference_batch_size=8,contexts=len(contexts),task2_contexts=sum(c['task']=='Task2' for c in contexts),
        selection='All1515 previously locked contexts; primary1445 Task2 contexts.70 Task1 contexts retained as reciprocal controls and exact forecast parity checks.',
        geometry=dict(urdf=geo['urdf'],urdf_sha256=sha(geo['urdf']),normal=normal.tolist(),slots_sha256=sha(GEOMETRY/'task1_slot_references.csv')),
        metrics=METRICS,task2_error='FK error relative to same-time Task2 demonstration; first5 commands stitched across all descent frames, release-tail last15 separately.',
        instruction_response='Signed(p_Task1-p_Task2) along fixed demonstration-release-to-Task1-slot axis; positive means Task1 instruction moves commands slotward relative to Task2.',
        limitations=['Swapped instructions on task-specific recorded states may be out of distribution; not a Task1 accuracy test or proof of causal task interference.',
            'Large prompt response does not imply correct Task2 behavior, task decoupling or generalization.',
            'No action propagation into future camera images, motor execution, contact/block movement or closed-loop success.',
            'Different historical training datasets/steps/normalizers; only matchedOFF10k/ON10k isolate the projection recipe at one seed.',
            'Original and laterTask2 targets and observation conditions differ; report separately.',
            'fp32_bf16 uses identical compute precision but each model own input processors; native preserves stored dtypes without autocast.'])
    write(out/'manifest.json',manifest);(out/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    link=ROOT/'var/research'/out.name
    if link.exists() or link.is_symlink():raise RuntimeError(f'Output link exists: {link}')
    link.symlink_to(out,target_is_directory=True)
    rows=[];audits=[];started=time.monotonic()
    for precision in args.precision:
        for label,path in selected_models.items():
            logging.info('Starting %s/%s (%d contexts x2 prompts)',precision,label,len(contexts))
            policy=load_policy_preserving_checkpoint_dtype(path,'cuda').eval();policy.requires_grad_(False)
            if precision=='fp32_bf16':policy.float()
            processor,post=make_pre_post_processors(policy_cfg=policy.config,pretrained_path=path)
            native_dtype_counts=dict(collections.Counter(str(p.dtype) for p in policy.parameters()))
            outputs={task:{} for task in prompts}
            batch_checks=0;repeat_max=0.;token_pair=None
            for group,current in groups.items():
                storage={task:[] for task in prompts}
                for first in range(0,len(current),8):
                    chunk=current[first:first+8]
                    noise=torch.stack([torch.randn(50,32,generator=torch.Generator().manual_seed(c['seed'])) for c in chunk]).cuda()
                    prepared={}
                    for task,prompt in prompts.items():
                        raw=[]
                        for c in chunk:
                            sample=dict(cache[(c['dataset'],c['load_index'])]);sample['task']=prompt;raw.append(sample)
                        prepared[task]=prepare_torch_batch(raw,processor,torch.device('cuda'))
                    # The model consumes no task_index; only language tokens/masks change.
                    image_state_keys=[k for k in prepared['Task1'] if k.startswith('observation.images.') or k=='observation.state']
                    assert all(torch.equal(prepared['Task1'][k],prepared['Task2'][k]) for k in image_state_keys)
                    tok='observation.language.tokens'
                    assert not torch.equal(prepared['Task1'][tok],prepared['Task2'][tok])
                    if token_pair is None:
                        token_pair={task:prepared[task][tok][0].cpu().tolist() for task in prompts}
                    for task in prompts:
                        policy.reset()
                        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='fp32_bf16'):
                            pred=post(policy.predict_action_chunk(prepared[task],noise=noise.clone())).float().cpu().numpy()
                        assert np.isfinite(pred).all();storage[task].append(pred)
                        if first==0 and group==next(iter(groups)):
                            policy.reset()
                            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='fp32_bf16'):
                                repeat=post(policy.predict_action_chunk(prepared[task],noise=noise.clone())).float().cpu().numpy()
                            repeat_max=max(repeat_max,float(np.abs(repeat-pred).max()))
                            assert repeat_max<=1e-5
                    batch_checks+=1
                for task in prompts:outputs[task][group]=np.concatenate(storage[task])
                logging.info('%s/%s %s complete',precision,label,group)
            for task in prompts:np.savez_compressed(out/f'{precision}_{label}_{task}_actions.npz',**outputs[task])
            # Same-batch and same-precision recheck against the completed10k experiment.
            parity=None
            if precision=='fp32_bf16' and label in ['OFF10K','ON10K']:
                prior=np.load(PAIR/'evaluation'/('OFF_010000_actions.npz' if label=='OFF10K' else 'GLOBAL_010000_actions.npz'))
                parity=0.
                for group,current in groups.items():
                    correct=np.stack([outputs[c['task']][group][i] for i,c in enumerate(current)])
                    parity=max(parity,float(np.abs(correct-prior[group]).max()))
                assert parity<=1e-4,('Prior natural-prompt forecast mismatch',label,parity)
            buckets=collections.defaultdict(list)
            for group,current in groups.items():
                for i,c in enumerate(current):
                    truth=actions[c['dataset']][c['episode']+(625 if c['source']=='Task1_branch' else 0)]
                    offset=c['release_frame']-c['frame']
                    first=max(0,offset-14) if c['protocol']=='release_chunk' else 0
                    last=offset+1 if c['protocol']=='release_chunk' else c['horizon']
                    gt=fk.points(truth[c['frame']+first:c['frame']+last])@plane*1000
                    p1=fk.points(outputs['Task1'][group][i][first:last])@plane*1000
                    p2=fk.points(outputs['Task2'][group][i][first:last])@plane*1000
                    slot=slots[('clean' if c['source']=='clean' else 'branch',c['color'])]@plane*1000
                    axis=slot-fk.points(truth[c['release_frame']])@plane*1000
                    if c['task']=='Task2':assert np.linalg.norm(axis)>5
                    axis=axis/max(np.linalg.norm(axis),1e-30)
                    key=c['source'],c['task'],c['protocol'],c['episode'],c['color'],c['noise_draw']
                    buckets[key].append((c['frame']+first,p1,p2,gt,slot,axis,c))
            for (source,observed_task,protocol,episode,color,draw),items in buckets.items():
                items.sort(key=lambda v:v[0])
                if protocol=='full_descent_refresh':
                    frames=np.concatenate([np.arange(v[0],v[0]+len(v[1])) for v in items])
                    assert np.array_equal(frames,np.arange(items[0][6]['start_frame'],items[0][6]['release_frame']+1))
                m=metrics(np.concatenate([v[1] for v in items]),np.concatenate([v[2] for v in items]),
                    np.concatenate([v[3] for v in items]),items[0][4],items[0][5])
                if observed_task=='Task1':
                    # Task2-target/axis scores are undefined on Task1 examples.
                    m={k:v if k=='prompt_response_rms_mm' else np.nan for k,v in m.items()}
                rows.append(dict(precision=precision,model=label,source=source,observed_task=observed_task,
                    protocol=protocol,episode=episode,color=color,noise_draw=draw,**m))
            audit=dict(precision=precision,model=label,parameter_dtypes=native_dtype_counts,
                identical_images_states_batches=batch_checks,language_token_ids=token_pair,
                repeated_forecast_max_difference_deg=repeat_max,previous_natural_prompt_parity_max_deg=parity)
            audits.append(audit);write(out/'input_and_precision_audits.json',audits)
            summarize(out,rows)
            write(out/'status.json',dict(completed=len(audits),total=len(args.precision)*len(selected_models),
                last_case=precision+'/'+label,elapsed_seconds=time.monotonic()-started))
            logging.info('Completed %s/%s; elapsed%.1fs',precision,label,time.monotonic()-started)
            del policy,processor,post,outputs,prepared;gc.collect();torch.cuda.empty_cache()
    episode,colors=summarize(out,rows)
    for label,path in selected_models.items():assert sha(path/'model.safetensors')==manifest['model_sha256'][label]
    write(out/'validation.json',dict(all_source_weights_unchanged=True,fk=fk_validation,
        input_and_precision_audits=audits,all_forecasts_finite=True,all_fixed_contexts_retained=True,
        all_dense_descent_frames_covered_once=True,no_optimization=True))
    (out/'COMPLETE').write_text('All fixed-cohort prompt swaps and precision controls completed.\n')
    logging.info('All comparisons complete')


if __name__=='__main__':main()
