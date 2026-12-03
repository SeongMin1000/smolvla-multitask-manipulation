#!/usr/bin/env python3
"""Matched 865-base OFF/global/module PCGrad cumulative pilot, expert FP32 only."""

import argparse
import collections
import csv
import hashlib
import json
import logging
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

ROOT = Path('/home/eslab/lerobot')
sys.path.insert(1, str(ROOT/'project/scripts/tools'))
from train_smolvla_same_color_pcgrad import (
    COLOR_NAMES, TASK1_EPISODE_RANGES, TASK2_EPISODE_RANGES, SameColorBalancedSampler,
    build_optimizer_and_scheduler, compute_accumulated_task_gradient, compute_pcgrad,
    resolve_local_path, save_compatible_checkpoint,
)
from smolvla_module_pcgrad import parameter_module_groups, compute_module_pcgrad
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.transforms.transforms import ImageTransforms, ImageTransformsConfig


TASK1_ID='eslab1234/smolvla_task1_hil_575_285k_v4_120ep_trimmed_merged'
TASK2_ID='eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged'


def configure_policy(policy):
    """Override full-FT parent flags before collecting optimizer parameters."""
    policy.config.train_expert_only=True
    policy.config.freeze_vision_encoder=True
    policy.config.train_state_proj=False
    policy.model.vlm_with_expert.train_expert_only=True
    policy.model.vlm_with_expert.freeze_vision_encoder=True
    policy.model.vlm_with_expert.set_requires_grad()
    policy.model.set_requires_grad()
    named=[(n,p) for n,p in policy.named_parameters() if p.requires_grad]
    assert len(named)==153 and sum(p.numel() for _,p in named)==99849312
    for _,p in named: p.data=p.data.float()
    assert not any(p.requires_grad for n,p in policy.named_parameters() if 'state_proj' in n)
    return named


def fingerprint_tensors(values):
    h=hashlib.blake2b(digest_size=16)
    for value in values:
        if isinstance(value,torch.Tensor): value=value.detach().cpu().contiguous().view(torch.uint8).numpy()
        h.update(np.asarray(value).tobytes())
    return h.hexdigest()


def split_sampler(sampler,split):
    for task,pools in [('Task1',sampler.t1_pools),('Task2',sampler.t2_pools)]:
        excluded=set(split[task])
        all_ids={e for group in pools.values() for e in group}
        if not excluded<=all_ids: raise ValueError(f'Unknown excluded episodes:{task}')
        for color in COLOR_NAMES:
            pools[color]={ep:frames for ep,frames in pools[color].items() if ep not in excluded}
            if not pools[color]: raise ValueError(f'Empty training pool:{task}/{color}')
        assert not ({ep for pool in pools.values() for ep in pool}&excluded)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['OFF','GLOBAL','MODULE'],required=True)
    parser.add_argument('--policy-path',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--split',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=1000)
    parser.add_argument('--schedule-steps',type=int,default=15000)
    parser.add_argument('--stop-after',type=int)
    parser.add_argument('--save-steps',type=int,nargs='+',default=[250,500,1000])
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',force=True)
    logger=logging.getLogger('cumulative_pcgrad')
    fh=logging.FileHandler(out/'train.log');fh.setFormatter(logging.Formatter('%(asctime)s %(message)s'));logger.addHandler(fh)
    torch.set_num_threads(8);torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    split=json.loads(args.split.read_text())['validation_episodes']
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update(task1_dataset=TASK1_ID,task2_dataset=TASK2_ID,microbatch_per_task=16,
                  micro_batch_size=8,lr=2e-6,final_lr=1e-6,warmup_steps=300,
                  grad_clip_norm=10.,paired_fm_randomness=True,trainable_fp32=True,
                  valid_frame_accumulation=True,image_augmentation='Color transforms only;max3;no affine',
                  validation_episodes=split,use_wandb=False,push_to_hub=False)
    (out/'actual_training_args.json').write_text(json.dumps(config,indent=2))
    (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    datasets={}
    for task,identifier in [('Task1',TASK1_ID),('Task2',TASK2_ID)]:
        datasets[task]=LeRobotDataset(identifier,root=resolve_local_path(identifier),return_uint8=True,
            image_transforms=ImageTransforms(ImageTransformsConfig(enable=True,max_num_transforms=3,random_order=False)),
            delta_timestamps={'action':[i/30 for i in range(50)]})
    assert datasets['Task1'].num_episodes==120 and datasets['Task2'].num_episodes==127
    sampler=SameColorBalancedSampler(
        resolve_local_path(TASK1_ID)/'meta/episodes/chunk-000/file-000.parquet',
        resolve_local_path(TASK2_ID)/'meta/episodes/chunk-000/file-000.parquet',
        TASK1_EPISODE_RANGES,TASK2_EPISODE_RANGES,batch_size_per_task=16,seed=args.seed)
    split_sampler(sampler,split)
    logger.info('Loading865 parent;mode=%s;train episodes T1=%d T2=%d',args.mode,
        sum(len(p) for p in sampler.t1_pools.values()),sum(len(p) for p in sampler.t2_pools.values()))
    policy=load_policy_preserving_checkpoint_dtype(args.policy_path,'cuda')
    named=configure_policy(policy);names,params=[n for n,_ in named],[p for _,p in named]
    groups=parameter_module_groups(names);assert len(groups)==21
    processor,_=make_pre_post_processors(policy_cfg=policy.config,pretrained_path=args.policy_path)
    precision=dict(trainable_parameter_elements_by_dtype={'torch.float32':99849312},
                   trainable_tensors=153,modules=21,frozen_backbone=True,frozen_state_projection=True)
    frozen_probe=[(n,p) for n,p in policy.named_parameters() if not p.requires_grad]
    frozen_hash=fingerprint_tensors([p for _,p in frozen_probe])
    precision['frozen_parameter_fingerprint_before']=frozen_hash
    (out/'precision_contract.json').write_text(json.dumps(precision,indent=2))
    opt,scheduler=build_optimizer_and_scheduler(params,2e-6,1e-6,300,args.schedule_steps)
    policy.train()
    beta=torch.distributions.Beta(1.5,1.)
    stop=args.stop_after or args.steps
    if not 1<=stop<=args.steps<=args.schedule_steps: raise ValueError('Invalid stop/schedule')
    fields=['step','color','loss_t1','loss_t2','loss_total','lr_used','global_cosine',
            'global_conflict','projection_applied','negative_modules','preclip_norm',
            'batch_fingerprint','input_probe_fingerprint','fm_fingerprint','step_time_s']
    started=time.monotonic()
    with (out/'training_metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for step in range(1,stop+1):
            tick=time.monotonic()
            color,idx1,idx2=sampler.sample_step()
            raw1=[datasets['Task1'][i] for i in idx1];raw2=[datasets['Task2'][i] for i in idx2]
            assert all(int(s['episode_index']) not in split[t] for t,raw in [('Task1',raw1),('Task2',raw2)] for s in raw)
            batch_hash=fingerprint_tensors([np.array(idx1,np.int64),np.array(idx2,np.int64)])
            input_hash=fingerprint_tensors([raw[k] for raw in [raw1[0],raw2[0]] for k in
                ['observation.images.top','observation.images.wrist','observation.state','action']])
            times=beta.sample((16,)).cuda()*.999+.001
            noise=torch.randn((16,50,32),device='cuda')
            fm_hash=fingerprint_tensors([noise,times])
            g1,l1=compute_accumulated_task_gradient(policy,params,raw1,processor,noise,times,8,torch.device('cuda'),True)
            g2,l2=compute_accumulated_task_gradient(policy,params,raw2,processor,noise,times,8,torch.device('cuda'),True)
            a,b,dot,cosine,conflict=compute_pcgrad(g1,g2)
            negative_modules=-1
            if args.mode=='OFF': a,b=g1,g2;applied=False
            elif args.mode=='GLOBAL': applied=conflict
            else:
                a,b,info=compute_module_pcgrad(g1,g2,groups)
                negative_modules=sum(r['conflict'] for r in info);applied=negative_modules>0
            final=[.5*(x+y) for x,y in zip(a,b,strict=True)]
            for p,g in zip(params,final,strict=True): p.grad=g
            norm=float(torch.nn.utils.clip_grad_norm_(params,10.))
            lr=opt.param_groups[0]['lr'];opt.step();opt.zero_grad(set_to_none=True);scheduler.step()
            if step==1:
                dtypes=sorted({str(v.dtype) for state in opt.state.values() for k,v in state.items() if k in ['exp_avg','exp_avg_sq']})
                assert dtypes==['torch.float32'];precision['optimizer_moment_dtypes']=dtypes
                (out/'precision_contract.json').write_text(json.dumps(precision,indent=2))
            row=dict(step=step,color=color,loss_t1=l1,loss_t2=l2,loss_total=.5*(l1+l2),lr_used=lr,
                global_cosine=cosine,global_conflict=int(conflict),projection_applied=int(applied),
                negative_modules=negative_modules,preclip_norm=norm,batch_fingerprint=batch_hash,
                input_probe_fingerprint=input_hash,fm_fingerprint=fm_hash,step_time_s=time.monotonic()-tick)
            writer.writerow(row)
            if step%10==0 or step==1:
                stream.flush()
                logger.info('%s %d/%d color=%s loss=%.6f global_cos=%+.3f projected=%s modules=%d %.2fs',
                    args.mode,step,stop,color,.5*(l1+l2),cosine,applied,negative_modules,row['step_time_s'])
                (out/'status.json').write_text(json.dumps(dict(mode=args.mode,step=step,total=stop,
                    elapsed_seconds=time.monotonic()-started,updated=time.strftime('%Y-%m-%dT%H:%M:%S%z'))))
            if step in args.save_steps or step==stop:
                saved=save_compatible_checkpoint(out,args.schedule_steps,step,policy,opt,scheduler,str(args.policy_path),logger)
                (saved/'pretrained_model/train_config_origin.json').write_text(json.dumps(dict(
                    note='train_config.json is the copied parent template; actual_training_args.json defines this custom two-dataset pilot.',
                    source=str(args.policy_path)),indent=2))
            del g1,g2,a,b,final,raw1,raw2,noise,times,g
    assert fingerprint_tensors([p for _,p in frozen_probe])==frozen_hash
    precision['all_frozen_parameters_unchanged']=True
    (out/'precision_contract.json').write_text(json.dumps(precision,indent=2))
    (out/'COMPLETE').write_text(f'{args.mode} cumulative training completed at{stop}; no remote upload.\n')
    logger.info('%s complete;elapsed=%.1fs',args.mode,time.monotonic()-started)


if __name__=='__main__': main()
