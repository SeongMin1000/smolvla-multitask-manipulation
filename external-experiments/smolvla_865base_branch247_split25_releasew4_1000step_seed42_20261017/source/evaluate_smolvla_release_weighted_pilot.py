#!/usr/bin/env python3
"""Evaluate one release-weighted candidate against retained matched controls."""

import argparse
import gc
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,required=True)
    args=parser.parse_args(); root=args.experiment.resolve(); source=root/'source'
    sys.path.insert(0,str(source/'base'));sys.path.insert(0,str(source))
    from evaluate_smolvla_pcgrad_learning_curve import build_reused_plan,get_scores
    from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
    from evaluate_smolvla_task1_retention import score
    from analyze_smolvla_descent_slot_direction import URDFFK
    from analyze_smolvla_gradient_conflict import prepare_torch_batch
    from analyze_smolvla_pcgrad_pilot_retention import bootstrap_delta
    from train_smolvla_pcgrad_pilot import configure_policy
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from safetensors import safe_open
    torch.set_num_threads(8)
    manifest=json.loads((root/'experiment_manifest.json').read_text())
    old=Path(manifest['control_experiment']);reference=Path(manifest['evaluation_reference'])
    fresh=Path(manifest['refreshed_control_evaluation'])
    _,roots,identifiers,parts,_=build_reused_plan(reference)
    plans={'original':json.loads((old/'evaluation/manifest.json').read_text())['plan'],
           'refreshed':json.loads((fresh/'manifest.json').read_text())['plan']}
    geometry=json.loads((reference/'direction_evaluation/validation.json').read_text())
    fk=URDFFK(geometry['urdf']);validation=fk.validate()
    normal=np.array(geometry['table_plane_normal']);plane=np.eye(3)-np.outer(normal,normal)
    slots_raw=pd.read_csv(reference/'direction_evaluation/task1_slot_references.csv')
    slots={(r.source,r.color):np.array([r.x_m,r.y_m,r.z_m]) for r in slots_raw.itertuples()
           if r.tcp_local_z_offset_m==0}
    out=root/'evaluation';out.mkdir(exist_ok=False)
    datasets={key:LeRobotDataset(identifiers[key],root=path,return_uint8=True) for key,path in roots.items()}
    cache={}
    for plan in plans.values():
        for p in plan:
            key=p['task'],p['source'],p['index']
            if key not in cache:cache[key]=datasets[key[:2]][p['index']]

    def inference(checkpoint,plan,label):
        print(f'Evaluating {label}',flush=True)
        policy=load_policy_preserving_checkpoint_dtype(checkpoint,'cuda');configure_policy(policy);policy.eval()
        for name in ['policy_preprocessor_step_5_normalizer_processor.safetensors',
                     'policy_postprocessor_step_0_unnormalizer_processor.safetensors']:
            assert (checkpoint/name).read_bytes()==(Path(manifest['base'])/name).read_bytes()
        processor,postprocessor=make_pre_post_processors(policy_cfg=policy.config,pretrained_path=checkpoint)
        predictions=np.empty((len(plan),50,6),np.float32)
        for begin in range(0,len(plan),32):
            current=plan[begin:begin+32]
            batch=prepare_torch_batch([cache[p['task'],p['source'],p['index']] for p in current],processor,torch.device('cuda'))
            batch.pop('action',None)
            noise=torch.stack([torch.randn(50,32,generator=torch.Generator().manual_seed(p['seed'])) for p in current]).cuda()
            policy.reset()
            with torch.inference_mode():predictions[begin:begin+len(current)]=postprocessor(policy.predict_action_chunk(batch,noise=noise)).cpu().numpy()
        assert np.isfinite(predictions).all()
        np.save(out/f'{label}_actions.npy',predictions)
        del policy,processor,postprocessor,batch,noise;gc.collect();torch.cuda.empty_cache()
        return predictions

    def scores(predictions,plan,scope,arm,step):
        rows=[]
        for pred,p in zip(predictions,plan,strict=True):
            frame=p['frame'];h=p['horizon'];offset=p['release_offset']
            ref=np.stack(parts[p['task'],p['source']][p['episode']].action.iloc[frame:frame+h])
            metrics=score(pred[:h],ref,fk,plane,frame,offset)
            metrics['signed_toward_slot_mm']=np.nan
            if p['task']=='T2':
                axis=plane@(slots[p['source'],p['color']]-fk.points(ref[offset]))
                if np.linalg.norm(axis)>.005:
                    axis/=np.linalg.norm(axis)
                    start=max(0,offset-14)
                    metrics['signed_toward_slot_mm']=float(((fk.points(pred[start:offset+1])-fk.points(ref[start:offset+1]))@plane@axis).mean()*1000)
            opened=np.flatnonzero(pred[:,5]>=35);first=int(opened[0]) if len(opened) else None
            metrics.update(full50_open_rate=float(first is not None),
                first_open_abs_delay_frames=float(abs(first-offset)) if first is not None else np.nan,
                first_open_delay_frames=float(first-offset) if first is not None else np.nan,
                opening_3d_mm=np.nan,opening_planar_mm=np.nan,opening_height_mm=np.nan)
            if first is not None:
                delta=(fk.points(pred[first])-fk.points(ref[offset]))*1000
                metrics.update(opening_3d_mm=float(np.linalg.norm(delta)),
                    opening_planar_mm=float(np.linalg.norm(delta@plane)),opening_height_mm=float(delta@normal))
            rows.append(dict(scope=scope,arm=arm,step=step,
                **{k:p[k] for k in ['task','source','pilot_split','segment_id','episode','color','repeat']},**metrics))
        return pd.DataFrame(rows)

    all_scores=[]
    for scope,plan in plans.items():
        controls=[('BASE',0)]+[('OFF',step) for step in ([250,500,1000] if scope=='original' else [1000])]
        if scope=='refreshed':controls += [('GLOBAL',1000),('MODULE',1000)]
        for arm,step in controls:
            directory=old/'evaluation' if scope=='original' else fresh
            label=f'{arm}_{step:06d}'
            prediction=np.load(directory/f'{label}_actions.npy',mmap_mode='r')
            frame=scores(prediction,plan,scope,arm,step)
            prior=pd.read_csv(directory/f'{label}_scores.csv' if scope=='original' else fresh/'forecast_scores.csv')
            if scope=='refreshed':prior=prior[prior.arm==arm].reset_index(drop=True)
            assert np.allclose(frame.planar_rmse_mm,prior.planar_rmse_mm,atol=1e-9,rtol=1e-10)
            all_scores.append(frame)
        for step in ([250,500,1000] if scope=='original' else [1000]):
            checkpoint=root/'WEIGHTED/checkpoints'/f'{step:06d}'/'pretrained_model'
            label=f'WEIGHTED_{step:06d}_{scope}'
            prediction=inference(checkpoint,plan,label)
            all_scores.append(scores(prediction,plan,scope,'WEIGHTED',step))
    frame=pd.concat(all_scores,ignore_index=True)
    frame.to_csv(out/'forecast_scores.csv',index=False)
    keys=['scope','arm','step','task','source','pilot_split','segment_id','episode','color']
    metrics=['planar_rmse_mm','planar_peak_mm','over10','over20','gripper_mae','contains_open','sustained_open',
             'signed_toward_slot_mm','full50_open_rate','first_open_abs_delay_frames','first_open_delay_frames',
             'opening_3d_mm','opening_planar_mm','opening_height_mm']
    segments=frame.groupby(keys,as_index=False)[metrics].mean();segments.to_csv(out/'segment_scores.csv',index=False)
    colors=segments.groupby(keys[:6]+['color'],as_index=False)[metrics].mean();colors.to_csv(out/'summary_by_color.csv',index=False)
    macro=colors.groupby(keys[:6],as_index=False)[metrics].mean();macro.to_csv(out/'summary_color_macro.csv',index=False)
    paired=[];rng=np.random.default_rng(20261017)
    for (scope,step),candidate in frame[frame.arm=='WEIGHTED'].groupby(['scope','step']):
        for control in ['OFF','BASE']:
            baseline=frame[(frame.scope==scope)&(frame.arm==control)&(frame.step==(0 if control=='BASE' else step))]
            match=['task','source','pilot_split','segment_id','episode','color','repeat']
            both=candidate.merge(baseline,on=match,suffixes=('_new','_ref'),validate='one_to_one')
            assert len(both)==869
            for group,part in both.groupby(['task','source','pilot_split']):
                for metric in metrics:
                    # Drop missing openings pairwise BEFORE averaging noise draws.
                    d=part[['segment_id','episode','color']].copy();d[metric]=part[metric+'_new']-part[metric+'_ref']
                    d=d.dropna().groupby(['segment_id','episode','color'],as_index=False)[metric].mean()
                    mean,low,high=bootstrap_delta(d,metric,rng)
                    if np.isfinite(mean):paired.append(dict(scope=scope,step=step,reference=control,
                        **dict(zip(['task','source','pilot_split'],group,strict=True)),metric=metric,
                        delta=mean,ci_low=low,ci_high=high,paired_segments=len(d)))
    pd.DataFrame(paired).to_csv(out/'paired_comparisons.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    final=macro[(macro.scope=='refreshed')&((macro.step==1000)|(macro.arm=='BASE'))]
    fig,axes=plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
    arms=['BASE','OFF','GLOBAL','MODULE','WEIGHTED']
    for row,(task,split) in enumerate([('T2','clean_reference'),('T2','pilot_validation')]):
        part=final[(final.task==task)&(final.pilot_split==split)].set_index('arm').reindex(arms)
        for col,(metric,title) in enumerate([('planar_rmse_mm','First6 planar RMSE(mm)'),
                ('first_open_abs_delay_frames','Absolute opening delay(frames)'),('opening_3d_mm','Opening position error(mm)')]):
            axes[row,col].bar(arms,part[metric],color=['#6b7280','#2563eb','#ea580c','#7c3aed','#16a34a'])
            axes[row,col].set_title(f'{split}: {title}');axes[row,col].tick_params(axis='x',rotation=25)
            axes[row,col].grid(axis='y',alpha=.2)
    fig.suptitle('Predeclared4x release-window loss; seed42; diagnostic command forecasts, no robot rollouts')
    fig.savefig(out/'comparison.png',dpi=150);fig.savefig(out/'comparison.pdf');plt.close(fig)
    validation.update(control_planar_scores_reproduced=True,matched_eval_noise_and_inputs=True,
        opening_comparisons='Conditional on both models opening in50; paired at forecast level before noise averaging.',
        limitations=['One seed and1000 steps; pilot holdout may overlap parent training.',
            'GT timestamps used for diagnostic anchors; no closed-loop or real-world success claims.',
            'Exploratory episode-bootstrap intervals, no multiplicity/training/calibration correction.',
            'Historical Clean spatial targets differ from corrected Placement targets; raw Clean geometric regression is not automatically undesirable.'])
    (out/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    (out/'COMPLETE').write_text('Candidate and retained controls evaluated at both input timings.\n')
    print(final[['arm','task','source','pilot_split','planar_rmse_mm','first_open_abs_delay_frames','opening_3d_mm','full50_open_rate']].round(4).to_string(index=False))


if __name__=='__main__':main()
