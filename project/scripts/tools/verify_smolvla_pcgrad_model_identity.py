#!/usr/bin/env python3
"""Freshly reload ON/OFF checkpoints, inspect dtypes, and regenerate fixed probes."""
import gc
import json
from pathlib import Path

import numpy as np
import torch

from analyze_smolvla_gradient_conflict import prepare_torch_batch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def main():
    torch.set_num_threads(8)
    out=Path('outputs/pcgrad_implementation_audit_20261015')
    evaluation=Path('outputs/train/smolvla_822base_branch247_samecolor_pcgrad_OFF_expertonly_lr2e6_15k_seed42/evaluation')
    manifest=json.loads((evaluation/'manifest.json').read_text())
    probe=next(i for i,p in enumerate(manifest['plan']) if p['source']=='branch' and p['color']=='Green')
    begin=(probe//32)*32
    selected=list(enumerate(manifest['plan']))[begin:begin+32]
    assert all(p['source']=='branch' for _,p in selected)
    identifier='eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged'
    dataset=LeRobotDataset(identifier,root=Path('/home/eslab/.cache/huggingface/lerobot')/identifier,return_uint8=True)
    raw=[dataset[p['index']] for _,p in selected]
    specs=dict(spec.split('=',1) for spec in manifest['config']['model'])
    outputs={};results={}
    for label in ['initial_PCGrad','initial_PCGrad_OFF']:
        print('Reloading',label,specs[label],flush=True)
        policy=SmolVLAPolicy.from_pretrained(specs[label]).to('cuda').eval()
        pre,post=make_pre_post_processors(policy_cfg=policy.config,pretrained_path=specs[label])
        dtypes={}
        for name,p in policy.named_parameters():
            if p.requires_grad:
                group=dtypes.setdefault(str(p.dtype),dict(tensors=0,elements=0))
                group['tensors']+=1;group['elements']+=p.numel()
        results[label]=dict(resolved_path=str(Path(specs[label]).resolve()),trainable_parameter_dtypes=dtypes)
        for seed_offset in [0,100003]:
            batch=prepare_torch_batch(raw,pre,torch.device('cuda'));batch.pop('action',None)
            noise=torch.stack([torch.randn(50,32,generator=torch.Generator().manual_seed(p['seed']+seed_offset)) for _,p in selected]).cuda()
            policy.reset()
            with torch.inference_mode():pred=post(policy.predict_action_chunk(batch,noise=noise)).cpu().numpy()
            outputs[(label,seed_offset)]=pred
            if seed_offset==0:
                saved=np.load(evaluation/f'{label}_actions.npy',mmap_mode='r')[[i for i,_ in selected]]
                results[label]['saved_vs_fresh_max_abs_difference']=float(np.abs(saved-pred).max())
        del policy,pre,post;gc.collect();torch.cuda.empty_cache()
    for seed_offset in [0,100003]:
        difference=np.abs(outputs[('initial_PCGrad',seed_offset)]-outputs[('initial_PCGrad_OFF',seed_offset)])
        results[f'paired_probe_seed_offset_{seed_offset}']=dict(arm_mean_abs_difference_deg=float(difference[:,:,:5].mean()),arm_max_abs_difference_deg=float(difference[:,:,:5].max()),identical_arrays=bool((difference==0).all()))
    results['probes']=[p for _,p in selected]
    results['note']='Fresh GPU reload of one exact original batch32, same observation order, per-context noise and two seed sets. This controls batch-shape-dependent numerical behavior.'
    (out/'fresh_model_reload_check.json').write_text(json.dumps(results,indent=2))
    print(json.dumps({k:v for k,v in results.items() if k!='probes'},indent=2))


if __name__=='__main__':main()
