#!/usr/bin/env python3
"""Counterfactual one-update test of Task1-induced Task2 slotward error.

Uses only pre-correction Clean episodes0:575, common expert FP32 derivatives,
fixed disjoint probe episodes, identical inference noise, and reset fresh AdamW.
No accumulated fine-tuning, model uploads, robot motion or checkpoint mutation.
"""

import argparse
import gc
import json
import logging
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'train'))
from train_smolvla_same_color_pcgrad import compute_accumulated_task_gradient,compute_pcgrad
from train_smolvla_pcgrad_pilot import configure_policy
from analyze_smolvla_transport_direction import COLORS,JOINTS,table,release_frame
from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_gradient_conflict import prepare_torch_batch
from evaluate_smolvla_descent import build_segments,load_policy_preserving_checkpoint_dtype
from evaluate_smolvla_task1_retention import CLEAN_ID
from diagnose_smolvla_full_descent import fm_randomness,digest,loss_value
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

BASE=Path('/home/eslab/.cache/huggingface/hub/models--eslab1234--smolvla_multitask_5blocks_v3_865ep_trimmed_from575_285k_fullft_lr1e5_150k/snapshots/eb236b515e2cc0e1e8d479d455aa733ec9eaaca9')
GEOMETRY=Path('outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation')
METRICS=['signed_slot_mm','positive_slot_mm','peak_positive_slot_mm','planar_rmse_mm',
         'slot_ge10','slot_ge20','slot_ge10_3frames','excess_slotward_motion_mm']


def write(path,obj):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(obj,indent=2)+'\n');temporary.replace(path)


def slot_error_metrics(error,axis):
    """Error in table-plane millimeters relative to SAME-TIME demo commands."""
    along=error@axis
    run=longest=0
    for flag in along>=10:
        run=run+1 if flag else 0;longest=max(longest,run)
    return dict(signed_slot_mm=float(along.mean()),positive_slot_mm=float(np.maximum(along,0).mean()),
        peak_positive_slot_mm=float(max(0,along.max())),planar_rmse_mm=float(np.sqrt((error*error).sum(1).mean())),
        slot_ge10=float((along>=10).any()),slot_ge20=float((along>=20).any()),
        slot_ge10_3frames=float(longest>=3),
        excess_slotward_motion_mm=float(along[-min(5,len(along)):].mean()-along[:min(5,len(along))].mean()))


def build_plan(args,out):
    clean=Path(CLEAN_ID)
    meta=json.loads((GEOMETRY/'validation.json').read_text());fk=URDFFK(meta['urdf']);fk.validate()
    normal=np.asarray(meta['table_plane_normal']);plane=np.eye(3)-np.outer(normal,normal)
    slot_data=pd.read_csv(GEOMETRY/'task1_slot_references.csv')
    slots={r.color:np.array([r.x_m,r.y_m,r.z_m]) for r in slot_data.itertuples()
           if r.source=='clean' and r.tcp_local_z_offset_m==0}
    raw=table(clean);raw=raw[raw.episode_index<575]
    assert raw.episode_index.nunique()==575 and np.isfinite(np.stack(raw.action)).all()
    parts={int(ep):p.sort_values('frame_index') for ep,p in raw.groupby('episode_index')}
    masks=json.loads((clean/'meta/rwfm_learn_segments.json').read_text())['episodes']
    runtime=json.loads(subprocess.check_output(['git','show','71c125aa3:project/config/runtime.json']))
    observe=np.array([runtime['poses']['observe'][k] for k in JOINTS])
    pools={'Task1':{c:[] for c in COLORS},'Task2':{c:[] for c in COLORS}}
    for ep,part in parts.items():
        if ep>=353:continue
        assert set(part.task_index)=={0}
        action=np.stack(part.action)
        for cycle in masks[str(ep)]['cycles']:
            color=COLORS[cycle['cycle_index']-1];start=cycle['mask_start_frame'];end=cycle['mask_end_frame']
            release=release_frame(action,start,end,observe)
            if release is not None and release-start>=14:
                pools['Task1'][color].append(dict(task='Task1',episode=ep,color=color,start_frame=start,
                    release_frame=release,end_frame=min(release+2,end-1)))
    task2,_,excluded=build_segments({'clean':clean})
    for s in task2:
        assert 353<=s['episode']<575 and s['hover_reference']=='historical'
        assert set(parts[s['episode']].task_index)=={1}
        pools['Task2'][s['color']].append(dict(s,task='Task2'))
    # Reserve physical episodes globally across all colors, before any update
    # selection. Geometry eligibility is data-only, never selected by model error.
    rng=np.random.default_rng(args.seed)
    reserved={};probes={}
    for task,count in [('Task1',2),('Task2',args.probe_episodes)]:
        eligible={}
        for color,items in pools[task].items():
            eligible[color]=set()
            for s in items:
                distance=np.linalg.norm(plane@(slots[color]-fk.points(np.asarray(parts[s['episode']].iloc[s['release_frame']].action))))
                if task=='Task1' or distance>.005:eligible[color].add(s['episode'])
        common=sorted(set.intersection(*eligible.values()))
        assert len(common)>=count+16,(task,len(common))
        reserved[task]=sorted(rng.choice(common,count,replace=False).tolist())
        probes[task]={color:[s for s in items if s['episode'] in reserved[task]] for color,items in pools[task].items()}
        assert all(len(v)==count for v in probes[task].values())
    plan=[]
    for ci,color in enumerate(COLORS):
        for repeat in range(args.repeats):
            select_rng=np.random.default_rng(args.seed+ci*10000+repeat*100)
            chosen={}
            for task in ['Task1','Task2']:
                pool=[s for s in pools[task][color] if s['episode'] not in reserved[task]]
                chosen[task]=[pool[i] for i in select_rng.choice(len(pool),16,replace=False)]
            for pi,(phase,fraction) in enumerate([('early',.15),('middle',.5),('late',.85)]):
                item=dict(condition=len(plan),color=color,repeat=repeat,phase=phase,lr=args.lr,
                    seed=args.seed+ci*10000+repeat*100+pi)
                for task in ['Task1','Task2']:
                    item[task]=[]
                    for s in chosen[task]:
                        frame=s['start_frame']+int(fraction*(s['release_frame']-s['start_frame']))
                        item[task].append(dict(s,frame=frame,index=int(parts[s['episode']].iloc[frame]['index'])))
                plan.append(item)
    # Prespecified smaller-step sensitivity uses the same middle-phase batches.
    if not args.skip_sensitivity:
        for item in list(plan):
            if item['phase']=='middle':plan.append(dict(item,condition=len(plan),lr=1e-7))
    if args.max_conditions:plan=plan[:args.max_conditions]
    contexts={}
    for ci,color in enumerate(COLORS):
        current=[]
        for task in ['Task1','Task2']:
            for ei,s in enumerate(probes[task][color]):
                starts=range(s['start_frame'],s['release_frame']+1,5) if task=='Task2' else []
                for frame in starts:
                    current.append(dict(s,protocol='full_descent_refresh',frame=frame,
                        horizon=min(5,s['release_frame']-frame+1),noise_draw=0,
                        index=int(parts[s['episode']].iloc[frame]['index']),
                        seed=args.seed+1000000+ci*10000+ei*1000+frame))
                anchor=max(s['start_frame'],s['release_frame']-47)
                for draw in range(2):
                    current.append(dict(s,protocol='release_chunk',frame=anchor,
                        horizon=min(50,s['release_frame']-anchor+3),noise_draw=draw,
                        index=int(parts[s['episode']].iloc[anchor]['index']),
                        seed=args.seed+2000000+(task=='Task2')*100000+ci*10000+ei*1000+draw))
        contexts[color]=current
    manifest=dict(config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        base=str(BASE),base_weight_sha256=digest(BASE/'model.safetensors'),data_root=str(clean.resolve()),
        data='Only originalClean episodes0:575 (Task1<353,Task2>=353); no later Placement correction, HIL or goal-angle changes.',
        task1_update='Normal post-grasp placement cycle, not artificially matched to a Task2 hover image.',
        task2_update='Recorded departure from exact historical hover through GT opening.',
        update='Standard50-action FM loss with original episode padding; no added phase mask, weights, augmentation or projection module variants.',
        candidates=dict(BASELINE='No update',T1_ONLY='0.5*g1',T2_ONLY='0.5*g2',MIX='0.5*(g1+g2)',PCGRAD='0.5*(project(g1,g2)+project(g2,g1))'),
        optimizer='Identical fresh AdamW per candidate/condition; lr2e-6 main,1e-7 sensitivity;betas(.9,.95),eps1e-8,wd1e-10,clip10. Not inherited historical moments.',
        scope='Common153 action-expert tensors inFP32; frozen VLM/vision/state projection. This is not a reproduction of865 full-FT.',
        reserved_probe_episodes=reserved,probe_contexts=contexts,plan=plan,
        urdf_sha256=digest(meta['urdf']),source_sha256=digest(__file__),
        slots={k:v.tolist() for k,v in slots.items()},table_plane_normal=normal.tolist(),
        primary='Task2 full-descent refreshed positive slotward error; compareT1_ONLY minusBASELINE, then PCGRAD minusMIX. Also report total planar error, peaks and sustained10mm events.',
        interpretation='A positive change fromTask1-only shows local damage on these fixed probes; PCGrad contribution requires improvement overMIX, not merely overTask1-only.',
        limitations=['Probe episodes never enter any tested update batch, but were likely seen during parent training.',
            'Fresh-state single-update local experiment; not historical cause identification or long-run training performance.',
            'Repeated conditions reuse probe episodes and batches across3 phases; not independent robot trials.',
            'Recorded observations and URDF commands, no contact, state propagation or physical success claims.',
            'Two update-batch seeds per color; exploratory follow-up after earlier null results.'])
    write(out/'manifest.json',manifest)
    return manifest,parts,pools,probes,fk,plane,slots


def summarize(out,rows,geometry):
    frame=pd.DataFrame(rows);frame.to_csv(out/'episode_scores.csv',index=False)
    group=['lr','condition','color','phase','repeat','candidate','task','protocol']
    # Average noise within each episode before averaging episodes/conditions.
    episode=frame.groupby(group+['episode'],as_index=False)[METRICS].mean()
    condition=episode.groupby(group,as_index=False)[METRICS].mean()
    condition.to_csv(out/'condition_scores.csv',index=False)
    bycolor=condition.groupby(['lr','candidate','task','protocol','color'],as_index=False)[METRICS].mean()
    bycolor.to_csv(out/'summary_by_color.csv',index=False)
    bycolor.groupby(['lr','candidate','task','protocol'],as_index=False)[METRICS].mean().to_csv(out/'summary_macro.csv',index=False)
    changes=[]
    for left,right in [('T1_ONLY','BASELINE'),('T2_ONLY','BASELINE'),('MIX','BASELINE'),('PCGRAD','BASELINE'),('PCGRAD','MIX')]:
        both=condition[condition.candidate==left].merge(condition[condition.candidate==right],
            on=['lr','condition','color','phase','repeat','task','protocol'],suffixes=('_new','_ref'),validate='one_to_one')
        for _,row in both.iterrows():
            changes.append(dict(candidate=left,reference=right,
                **{k:row[k] for k in ['lr','condition','color','phase','repeat','task','protocol']},
                **{m:row[m+'_new']-row[m+'_ref'] for m in METRICS}))
    change=pd.DataFrame(changes);change.to_csv(out/'paired_condition_changes.csv',index=False)
    color=change.groupby(['lr','candidate','reference','task','protocol','color'],as_index=False)[METRICS].mean()
    color.to_csv(out/'paired_by_color.csv',index=False)
    color.groupby(['lr','candidate','reference','task','protocol'],as_index=False)[METRICS].mean().to_csv(out/'paired_macro.csv',index=False)
    counts=[]
    for (lr,protocol),part in change[(change.task=='Task2')].groupby(['lr','protocol']):
        def select(candidate,reference):return part[(part.candidate==candidate)&(part.reference==reference)].set_index('condition')
        t1=select('T1_ONLY','BASELINE');mixed=select('MIX','BASELINE');projected=select('PCGRAD','MIX')
        for tolerance in [1e-4,.1]:
            harmed=t1.positive_slot_mm>tolerance
            mix_harmed=mixed.positive_slot_mm>tolerance
            improved=projected.positive_slot_mm < -tolerance
            restored=(mixed.positive_slot_mm+projected.positive_slot_mm)<=tolerance
            counts.append(dict(lr=lr,protocol=protocol,tolerance_mm=tolerance,conditions=len(t1),
                T1_only_worsens_slot_bias=int(harmed.sum()),MIX_worsens_slot_bias=int(mix_harmed.sum()),
                PCGrad_better_than_MIX=int(improved.sum()),PCGrad_worse_than_MIX=int((projected.positive_slot_mm>tolerance).sum()),
                PCGrad_better_bias_and_planar_not_worse=int((improved&(projected.planar_rmse_mm<=tolerance)).sum()),
                T1_and_MIX_harm_conditions=int((harmed&mix_harmed).sum()),
                PCGrad_improves_when_T1_and_MIX_harm=int((harmed&mix_harmed&improved).sum()),
                PCGrad_restores_baseline_when_T1_and_MIX_harm=int((harmed&mix_harmed&restored).sum())))
    pd.DataFrame(counts).to_csv(out/'condition_counts.csv',index=False)
    pd.DataFrame(geometry).to_csv(out/'update_geometry.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
    for ri,protocol in enumerate(['full_descent_refresh','release_chunk']):
        for ci,(metric,title) in enumerate([('positive_slot_mm','Positive slotward error'),('peak_positive_slot_mm','Peak slotward error'),('planar_rmse_mm','Total planar RMSE')]):
            ax=axes[ri,ci]
            for j,(candidate,reference,label) in enumerate([('T1_ONLY','BASELINE','Task1-only vsbefore'),('MIX','BASELINE','Mixed vsbefore'),('PCGRAD','MIX','PCGrad vsmixed')]):
                values=color[(color.lr==2e-6)&(color.protocol==protocol)&(color.task=='Task2')&(color.candidate==candidate)&(color.reference==reference)].set_index('color').reindex(COLORS)
                ax.bar(np.arange(5)+(j-1)*.25,values[metric],width=.25,label=label)
            ax.axhline(0,color='black',lw=.8);ax.set_xticks(np.arange(5),COLORS);ax.set_title(f'{protocol}: {title}')
            ax.set_ylabel('Paired change(mm)');ax.grid(axis='y',alpha=.2)
            if ci==0:ax.legend(fontsize=8)
    fig.suptitle('865 originalClean: one fresh-Adam expert update; negative means lower error; no robot rollouts')
    fig.savefig(out/'comparison.png',dpi=150);fig.savefig(out/'comparison.pdf');plt.close(fig)
    return color


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--probe-episodes',type=int,default=4)
    parser.add_argument('--repeats',type=int,default=2)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--lr',type=float,default=2e-6)
    parser.add_argument('--skip-sensitivity',action='store_true')
    parser.add_argument('--max-conditions',type=int)
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',force=True)
    handler=logging.FileHandler(out/'run.log');handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'));logging.getLogger().addHandler(handler)
    torch.set_num_threads(8)
    manifest,parts,pools,probes,fk,plane,slots=build_plan(args,out)
    (out/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    logging.info('Plan: %d conditions; reservedTask2=%s; contexts/color=%s',len(manifest['plan']),manifest['reserved_probe_episodes']['Task2'],{c:len(v) for c,v in manifest['probe_contexts'].items()})
    if args.plan_only:return
    dataset=LeRobotDataset(CLEAN_ID,root=Path(CLEAN_ID),delta_timestamps={'action':[i/30 for i in range(50)]},return_uint8=True)
    cache={}
    def sample(index):
        if index not in cache:cache[index]=dataset[index]
        return cache[index]
    policy=load_policy_preserving_checkpoint_dtype(BASE,'cuda');named=configure_policy(policy);policy.eval()
    params=[p for _,p in named];originals=[p.detach().clone() for p in params]
    processor,postprocessor=make_pre_post_processors(policy_cfg=policy.config,pretrained_path=BASE)
    probe_batches={};before_predictions={};before_losses={};all_rows=[];geometries=[]
    def restore():
        with torch.no_grad():
            for p,old in zip(params,originals,strict=True):p.copy_(old)
        policy.zero_grad(set_to_none=True);policy.reset()
    def infer(color):
        contexts=manifest['probe_contexts'][color];batch,noise=probe_batches[color]
        forecasts=[]
        for begin in range(0,len(contexts),32):
            current={k:(v[begin:begin+32] if isinstance(v,torch.Tensor) and v.shape[0]==len(contexts) else v) for k,v in batch.items()}
            policy.reset()
            with torch.inference_mode():pred=postprocessor(policy.predict_action_chunk(current,noise=noise[begin:begin+32].clone())).cpu().numpy()
            assert np.isfinite(pred).all();forecasts.append(pred)
        return np.concatenate(forecasts)
    def score_actions(color,predictions):
        grouped={}
        for pred,c in zip(predictions,manifest['probe_contexts'][color],strict=True):
            key=c['task'],c['protocol'],c['episode'],c['noise_draw']
            if c['protocol']=='release_chunk':
                offset=c['release_frame']-c['frame'];start=max(0,offset-14);stop=offset+1
            else:start=0;stop=c['horizon']
            truth=np.stack(parts[c['episode']].action.iloc[c['frame']+start:c['frame']+stop])
            error=(fk.points(pred[start:stop])-fk.points(truth))@plane*1000
            axis=plane@(slots[color]-fk.points(np.asarray(parts[c['episode']].iloc[c['release_frame']].action)))
            valid=np.linalg.norm(axis)>.005
            axis=axis/np.linalg.norm(axis) if valid else np.full(3,np.nan)
            grouped.setdefault(key,[]).append((c['frame']+start,error,axis))
        result=[]
        for (task,protocol,episode,draw),values in grouped.items():
            values.sort(key=lambda x:x[0]);error=np.concatenate([v[1] for v in values]);axis=values[0][2]
            metrics=slot_error_metrics(error,axis) if task=='Task2' else {
                **{m:np.nan for m in METRICS},'planar_rmse_mm':float(np.sqrt((error*error).sum(1).mean()))}
            result.append(dict(task=task,protocol=protocol,episode=episode,noise_draw=draw,**metrics))
        return result
    def probe_fm(color,task):
        raw=[]
        for s in probes[task][color]:
            anchor=max(s['start_frame'],s['release_frame']-47);raw.append(sample(int(parts[s['episode']].iloc[anchor]['index'])))
        noise,times=fm_randomness(len(raw),args.seed+3000000+COLORS.index(color)*10000+(task=='Task2')*1000,'cuda')
        return loss_value(policy,params,raw,processor,noise,times,8,torch.device('cuda'))
    for color,contexts in manifest['probe_contexts'].items():
        raw=[sample(c['index']) for c in contexts]
        batch=prepare_torch_batch(raw,processor,torch.device('cuda'));batch.pop('action',None)
        noise=torch.stack([torch.randn(50,32,generator=torch.Generator().manual_seed(c['seed'])) for c in contexts]).cuda()
        probe_batches[color]=(batch,noise)
        before_predictions[color]=infer(color)
        before_losses[color]={t:probe_fm(color,t) for t in ['Task1','Task2']}
        write(out/f'{color}_probe_contexts.json',contexts)
        logging.info('Baseline %s, contexts=%d',color,len(contexts))
    started=time.monotonic()
    for item in manifest['plan']:
        restore();color=item['color'];raw={}
        for task in ['Task1','Task2']:
            assert all(c['episode'] not in manifest['reserved_probe_episodes'][task] for c in item[task])
            raw[task]=[sample(c['index']) for c in item[task]]
            assert all(int(s['episode_index'])==c['episode'] and int(s['frame_index'])==c['frame'] for s,c in zip(raw[task],item[task],strict=True))
            assert all(('place each block separately' in s['task'])==(task=='Task1') for s in raw[task])
        gradients=[];update_losses=[];update_random={}
        for task in ['Task1','Task2']:
            noise,times=fm_randomness(16,item['seed'],'cuda')
            update_random[task]=(noise,times)
            g,loss=compute_accumulated_task_gradient(policy,params,raw[task],processor,noise,times,8,torch.device('cuda'),True)
            gradients.append(g);update_losses.append(loss)
        g1,g2=gradients;a,b,dot,cosine,conflict=compute_pcgrad(g1,g2)
        candidates={'T1_ONLY':[.5*g for g in g1],'T2_ONLY':[.5*g for g in g2],
            'MIX':[.5*(x+y) for x,y in zip(g1,g2,strict=True)],
            'PCGRAD':[.5*(x+y) for x,y in zip(a,b,strict=True)]}
        common={k:item[k] for k in ['condition','color','phase','repeat','lr']}
        forecasts={'BASELINE':before_predictions[color]};geometry=dict(common,cosine=cosine,conflict=conflict,
            update_loss_T1=update_losses[0],update_loss_T2=update_losses[1],**{'probe_'+t+'_before':v for t,v in before_losses[color].items()})
        for candidate,grads in candidates.items():
            restore();optimizer=torch.optim.AdamW(params,lr=item['lr'],betas=(.9,.95),eps=1e-8,weight_decay=1e-10)
            for p,g in zip(params,grads,strict=True):p.grad=g
            geometry[candidate+'_preclip_norm']=float(torch.nn.utils.clip_grad_norm_(params,10.))
            optimizer.step();optimizer.zero_grad(set_to_none=True)
            forecasts[candidate]=infer(color)
            for task in ['Task1','Task2']:
                geometry['probe_'+task+'_after_'+candidate]=probe_fm(color,task)
                noise,times=update_random[task]
                geometry['update_'+task+'_after_'+candidate]=loss_value(policy,params,raw[task],processor,
                    noise,times,8,torch.device('cuda'))
            del optimizer
        if not conflict:assert np.array_equal(forecasts['PCGRAD'],forecasts['MIX'])
        restore();assert all(torch.equal(p,old) for p,old in zip(params,originals,strict=True))
        np.savez_compressed(out/f'condition_{item["condition"]:03d}_actions.npz',**forecasts)
        for candidate,prediction in forecasts.items():
            all_rows.extend([dict(common,candidate=candidate,**r) for r in score_actions(color,prediction)])
        geometries.append(geometry)
        pd.DataFrame(all_rows).to_csv(out/'episode_scores.csv',index=False)
        pd.DataFrame(geometries).to_csv(out/'update_geometry.csv',index=False)
        write(out/'status.json',dict(completed=len(geometries),total=len(manifest['plan']),color=color,
            phase=item['phase'],lr=item['lr'],elapsed_seconds=time.monotonic()-started))
        logging.info('%d/%d %s %s repeat%d lr%.1g cosine%+.3f, elapsed%.0fs',len(geometries),len(manifest['plan']),color,item['phase'],item['repeat'],item['lr'],cosine,time.monotonic()-started)
        del gradients,g1,g2,a,b,candidates,forecasts,raw,grads,g,update_random;gc.collect()
    color=summarize(out,all_rows,geometries)
    assert digest(BASE/'model.safetensors')==manifest['base_weight_sha256']
    write(out/'validation.json',dict(original_checkpoint_file_unchanged=True,parameters_restored_exactly_after_each_condition=True,
        all_candidates_identical_start_and_fresh_optimizer=True,global_probe_episode_split=True,
        no_corrected_placement_examples=True,expert_tensors=153,expert_dtype='float32',
        nonconflicting_PCGrad_forecasts_equal_MIX=True,conditions=len(geometries),
        heldout_from_parent_training=False,closed_loop=False,limitations=manifest['limitations']))
    (out/'COMPLETE').write_text('Task1-only and matched MIX/PCGrad local slot-bias test complete.\n')
    print(pd.read_csv(out/'paired_macro.csv').round(6).to_string(index=False))


if __name__=='__main__':main()
