#!/usr/bin/env python3
"""Read-only checkpoint diagnostic: actual gradient and BF16/FP32 update probes."""
import json
from pathlib import Path

import torch

from analyze_smolvla_gradient_conflict import prepare_torch_batch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def main():
    torch.set_num_threads(8)
    checkpoint='outputs/train/smolvla_822base_branch247_samecolor_pcgrad_OFF_expertonly_lr2e6_15k_seed42/checkpoints/015000/pretrained_model'
    dataset_id='eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged'
    data=LeRobotDataset(dataset_id,root=Path('/home/eslab/.cache/huggingface/lerobot')/dataset_id,
        delta_timestamps={'action':[i/30 for i in range(50)]},return_uint8=True)
    manifest=json.loads(Path('outputs/descent_stages_822_initial_pcgrad_725_v2_20261015/manifest.json').read_text())
    context=next(p for p in manifest['plan'] if p['source']=='branch' and p['color']=='Green')
    policy=SmolVLAPolicy.from_pretrained(checkpoint).cuda()
    pre,_=make_pre_post_processors(policy_cfg=policy.config,pretrained_path=checkpoint)
    # Convert only this temporary in-memory copy; no checkpoint or run is edited.
    for p in policy.parameters():
        if p.requires_grad:p.data=p.data.float()
    policy.train()
    batch=prepare_torch_batch([data[context['index']]],pre,torch.device('cuda'))
    noise=torch.randn(1,50,32,generator=torch.Generator().manual_seed(42)).cuda()
    loss,_=policy.forward(batch,noise=noise,time=torch.tensor([.5],device='cuda'))
    name,parameter=next((name,p) for name,p in policy.named_parameters() if name.endswith('lm_expert.layers.0.self_attn.q_proj.weight'))
    gradient=torch.autograd.grad(loss,[parameter])[0].detach()
    results=dict(fp32_trainable_forward_backward_finite=bool(torch.isfinite(loss)&torch.isfinite(gradient).all()),
                 sample=context,probe_parameter=name,loss=float(loss.detach()),
                 note='Actual observed batch gradient held constant on a cloned tensor for an arithmetic probe. This is not a retrained or evaluated FP32 model.')
    for dtype in [torch.bfloat16,torch.float32]:
        clone=torch.nn.Parameter(parameter.detach().clone().to(dtype=dtype))
        start=clone.detach().clone()
        optimizer=torch.optim.AdamW([clone],lr=2e-6,betas=(.9,.95),eps=1e-8,weight_decay=1e-10)
        row={}
        for step in range(1,101):
            clone.grad=gradient.to(dtype=dtype);optimizer.step();optimizer.zero_grad(set_to_none=True)
            if step in [1,100]:
                row[f'changed_fraction_after_{step}_steps']=float((clone.detach()!=start).float().mean())
                row[f'mean_abs_change_after_{step}_steps']=float((clone.detach().float()-start.float()).abs().mean())
        results[str(dtype)]=row
    Path('outputs/pcgrad_implementation_audit_20261015/actual_gradient_precision_probe.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
