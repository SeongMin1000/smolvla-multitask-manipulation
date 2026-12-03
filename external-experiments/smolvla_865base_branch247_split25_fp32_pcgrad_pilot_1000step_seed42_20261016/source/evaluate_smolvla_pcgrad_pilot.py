#!/usr/bin/env python3
"""Fixed-cohort evaluation of the cumulative three-arm 865-base pilot."""
import argparse
import gc
import json
import logging
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT=Path('/home/eslab/lerobot')
sys.path.insert(1,str(ROOT/'project/scripts/train'))
from train_smolvla_pcgrad_pilot import configure_policy
from evaluate_smolvla_pcgrad_learning_curve import build_reused_plan,get_scores,write_json
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from evaluate_smolvla_task1_retention import sha
from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_gradient_conflict import prepare_torch_batch
from analyze_smolvla_transport_direction import COLORS
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

METRICS=['planar_rmse_mm','signed_toward_slot_mm','along_slot_mae_mm','positive_slot_error_mm',
         'arm_rmse_deg','gripper_mae','contains_open','sustained_open']


def summarize(out,frame):
    keys=['arm','step','task','source','pilot_split','segment_id','episode','color']
    segments=frame.groupby(keys,as_index=False)[METRICS].mean()
    segments.to_csv(out/'segment_scores.csv',index=False)
    colors=segments.groupby(['arm','step','task','source','pilot_split','color'],as_index=False)[METRICS].mean()
    colors.to_csv(out/'summary_by_color.csv',index=False)
    macro=colors.groupby(['arm','step','task','source','pilot_split'],as_index=False)[METRICS].mean()
    macro.to_csv(out/'summary_color_macro.csv',index=False)
    pairs=[];rng=np.random.default_rng(20261017)
    for candidate,reference in [('GLOBAL','OFF'),('MODULE','OFF'),('MODULE','GLOBAL')]:
        merged=segments[segments.arm==candidate].merge(segments[segments.arm==reference],
            on=['step','task','source','pilot_split','segment_id','episode','color'],suffixes=('_new','_ref'),validate='one_to_one')
        for (step,task,source,split),group in merged.groupby(['step','task','source','pilot_split']):
            for metric in METRICS:
                d=group[['episode','color']].copy();d['delta']=group[metric+'_new']-group[metric+'_ref'];d=d.dropna()
                if d.empty:continue
                if source=='clean':
                    matrix=d.pivot(index='episode',columns='color',values='delta').to_numpy()
                    sampled=matrix[rng.integers(len(matrix),size=(5000,len(matrix)))]
                    boot=np.nanmean(np.nanmean(sampled,axis=1),axis=1)
                else:
                    boot=np.mean([rng.choice(v.delta.to_numpy(),(5000,len(v)),replace=True).mean(1)
                                  for _,v in d.groupby('color')],axis=0)
                pairs.append(dict(candidate=candidate,reference=reference,step=step,task=task,
                    source=source,pilot_split=split,metric=metric,delta=d.groupby('color').delta.mean().mean(),
                    ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),episodes=d.episode.nunique()))
    pd.DataFrame(pairs).to_csv(out/'paired_comparisons.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
    for row,task in enumerate(['T1','T2']):
        for col,split in enumerate(['pilot_train','pilot_validation','clean_reference']):
            ax=axes[row,col];d=macro[(macro.task==task)&(macro.pilot_split==split)]
            for arm,color in [('OFF','#64748b'),('GLOBAL','#2563eb'),('MODULE','#e76f00')]:
                curve=pd.concat([d[d.step==0],d[d.arm==arm]]).sort_values('step')
                ax.plot(curve.step,curve.planar_rmse_mm,marker='o',label=arm,color=color)
            ax.set_title(f'{task}: {split}');ax.set_xlabel('Additional training steps')
            ax.set_ylabel('Last-0.5s planar RMSE (URDF mm)');ax.grid(alpha=.25);ax.legend()
    fig.suptitle('865-base cumulative pilot: within-pilot validation may overlap parent training; no robot rollouts')
    fig.savefig(out/'pilot_learning_curves.png',dpi=160);fig.savefig(out/'pilot_learning_curves.pdf');plt.close(fig)
    return macro


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--reference-root',type=Path,required=True)
    parser.add_argument('--phase',choices=['baseline','complete'],required=True)
    args=parser.parse_args();root=args.experiment.resolve();out=root/'evaluation';out.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',force=True);torch.set_num_threads(8)
    experiment=json.loads((root/'experiment_manifest.json').read_text())
    split=json.loads((root/'episode_split.json').read_text())['validation_episodes']
    plan,roots,identifiers,parts,_=build_reused_plan(args.reference_root)
    for p in plan:
        p['pilot_split']='clean_reference' if p['source']=='clean' else (
            'pilot_validation' if p['episode'] in split['Task1' if p['task']=='T1' else 'Task2'] else 'pilot_train')
    geometry=json.loads((args.reference_root/'direction_evaluation/validation.json').read_text())
    fk=URDFFK(geometry['urdf']);validation=fk.validate();normal=np.array(geometry['table_plane_normal'])
    plane=np.eye(3)-np.outer(normal,normal)
    slot_frame=pd.read_csv(args.reference_root/'direction_evaluation/task1_slot_references.csv')
    slots={(r.source,r.color):np.array([r.x_m,r.y_m,r.z_m]) for r in slot_frame.itertuples() if r.tcp_local_z_offset_m==0}
    manifest=dict(plan=plan,source_sha256=sha(__file__),urdf_sha256=sha(geometry['urdf']),
        inference_batch_size=32,contexts_per_model=len(plan),
        limitations=['Pilot-validation episodes excluded from all three additional training runs, but may overlap parent865 training.',
            'One training seed; exploratory intervals exclude training/calibration uncertainty and multiplicity correction.',
            'Recorded observations, URDF command positions; no motor/contact/block simulation or physical-success claim.',
            'Task1 command-opening landmarks are not exhaustive manual contact labels; original cohort exclusions retained.'])
    if (out/'manifest.json').exists():assert json.loads((out/'manifest.json').read_text())['plan']==plan
    write_json(out/'manifest.json',manifest)
    pd.DataFrame(plan).groupby(['task','source','pilot_split']).agg(contexts=('index','size'),episodes=('episode','nunique')).to_csv(out/'cohort_counts.csv')
    datasets={k:LeRobotDataset(identifiers[k],root=r,return_uint8=True) for k,r in roots.items()}
    cache={}
    for p in plan:
        key=p['task'],p['source'],p['index']
        if key not in cache:cache[key]=datasets[key[:2]][p['index']]
    specs=[('BASE',0,Path(experiment['base']))]
    if args.phase=='complete':specs += [(arm,step,root/arm/'checkpoints'/f'{step:06d}'/'pretrained_model')
        for step in [250,500,1000] for arm in ['OFF','GLOBAL','MODULE']]
    all_scores=[];identities={}
    for arm,step,path in specs:
        label=f'{arm}_{step:06d}';dest=out/f'{label}_actions.npy'
        identities[label]=dict(path=str(path),sha256=sha(path/'model.safetensors'))
        for artifact in ['policy_preprocessor_step_5_normalizer_processor.safetensors','policy_postprocessor_step_0_unnormalizer_processor.safetensors']:
            assert sha(path/artifact)==sha(Path(experiment['base'])/artifact)
        if dest.exists():
            predictions=np.load(dest)
        else:
            logging.info('Evaluating %s',label)
            policy=load_policy_preserving_checkpoint_dtype(path,'cuda');configure_policy(policy);policy.eval()
            processor,postprocessor=make_pre_post_processors(policy_cfg=policy.config,pretrained_path=path)
            predictions=np.empty((len(plan),50,6),np.float32)
            for begin in range(0,len(plan),32):
                current=plan[begin:begin+32]
                batch=prepare_torch_batch([cache[p['task'],p['source'],p['index']] for p in current],processor,torch.device('cuda'))
                batch.pop('action',None)
                noise=torch.stack([torch.randn(50,32,generator=torch.Generator().manual_seed(p['seed'])) for p in current]).cuda()
                policy.reset()
                with torch.inference_mode():pred=postprocessor(policy.predict_action_chunk(batch,noise=noise)).cpu().numpy()
                assert np.isfinite(pred).all();predictions[begin:begin+len(current)]=pred
            np.save(dest,predictions)
            del policy,processor,postprocessor,batch,noise,pred;gc.collect();torch.cuda.empty_cache()
        assert predictions.shape==(len(plan),50,6) and np.isfinite(predictions).all()
        scores=get_scores(predictions,plan,parts,fk,plane,slots,arm,step)
        scores['pilot_split']=[p['pilot_split'] for p in plan]
        scores['positive_slot_error_mm']=.5*(scores.along_slot_mae_mm+scores.signed_toward_slot_mm)
        scores.to_csv(out/f'{label}_scores.csv',index=False);all_scores.append(scores)
        write_json(out/'status.json',dict(completed=label,updated=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    frame=pd.concat(all_scores,ignore_index=True);frame.to_csv(out/'forecast_scores.csv',index=False)
    write_json(out/'checkpoint_identities.json',identities)
    if args.phase=='complete':
        summarize(out,frame)
        validation.update(all_predictions_finite=True,models=10,expert_fp32=True,matched_inference_batches=True,
            within_pilot_episode_split=True,held_out_from_all_parent_training=False,closed_loop=False,
            limitations=manifest['limitations'])
        write_json(out/'validation.json',validation);(out/'COMPLETE').write_text('All three arms and saved steps evaluated.\n')
    else:
        (out/'BASELINE_COMPLETE').write_text('Frozen FP32-expert865 baseline complete.\n')
    logging.info('%s evaluation complete',args.phase)


if __name__=='__main__':main()
