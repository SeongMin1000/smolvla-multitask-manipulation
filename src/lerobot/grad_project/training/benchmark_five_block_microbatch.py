"""Compare effective batch32 microbatch layouts without changing the paused run."""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.grad_project.training.train_five_block_baseline import ROOT, SEED, BalancedBatches, configure, write_json
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--microbatch', type=int, choices=(8,16,32), required=True)
    p.add_argument('--round', type=int, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    manifest = json.loads((args.run/'split.json').read_text())
    base, config = configure()
    policy = SmolVLAPolicy.from_pretrained(base,config=config).float().cuda().train()
    params = [p for p in policy.parameters() if p.requires_grad]
    stats = {k:{s:torch.tensor(v) for s,v in d.items()} for k,d in manifest['train_only_stats'].items()}
    pre,_ = make_smolvla_pre_post_processors(config,stats)
    optimizer = torch.optim.AdamW(params,lr=1e-4,betas=(.9,.95),eps=1e-8,weight_decay=1e-10)
    dataset = LeRobotDataset(manifest['repo_id'],root=ROOT,video_backend='pyav',
                            delta_timestamps={'action':[i/20 for i in range(50)]})
    warmup, measured = 8, 40
    loader = DataLoader(dataset,batch_sampler=BalancedBatches(manifest['episodes'],warmup+measured),
                        num_workers=4,prefetch_factor=1,persistent_workers=True,
                        multiprocessing_context='spawn',generator=torch.Generator().manual_seed(SEED))
    it = iter(loader)
    records=[]
    torch.cuda.reset_peak_memory_stats()
    for step in range(warmup+measured):
        torch.cuda.synchronize()
        started=time.perf_counter()
        raw=next(it)
        loaded=time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        total=0.
        for offset in range(0,32,args.microbatch):
            batch=pre({k:v[offset:offset+args.microbatch] for k,v in raw.items()})
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss,_=policy(batch)
            assert torch.isfinite(loss)
            (loss/(32//args.microbatch)).backward()
            total+=float(loss.detach())/(32//args.microbatch)
        torch.nn.utils.clip_grad_norm_(params,10.,error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        ended=time.perf_counter()
        if step>=warmup:
            records.append({'step':step+1,'total_s':ended-started,'data_wait_s':loaded-started,
                            'compute_and_preprocess_s':ended-loaded,'loss':total})
        if step%10==0:
            print(json.dumps({'microbatch':args.microbatch,'step':step+1,'seconds':ended-started}),flush=True)
    times=np.array([r['total_s'] for r in records])
    result={'microbatch':args.microbatch,'accumulation':32//args.microbatch,'effective_batch':32,
            'round':args.round,'warmup_steps':warmup,'measured_steps':measured,
            'mean_seconds':float(times.mean()),'median_seconds':float(np.median(times)),
            'p95_seconds':float(np.quantile(times,.95)),'samples_per_second':float(32/times.mean()),
            'mean_data_wait_s':float(np.mean([r['data_wait_s'] for r in records])),
            'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,
            'peak_reserved_gib':torch.cuda.max_memory_reserved()/1024**3,
            'full_150k_hours_excluding_validation':float(times.mean()*150000/3600),
            'conditions':'same public base, task-balanced frame IDs, optimizer, workers, resolution, fp32/bf16; isolated fresh process; original training paused with VRAM retained',
            'note':'microbatch grouping changes random-number consumption and floating-point reduction; losses are not an accuracy comparison',
            'records':records}
    write_json(args.output/'result.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='records'}),flush=True)
    del it,loader,policy,optimizer
    gc.collect()


if __name__=='__main__':
    main()
