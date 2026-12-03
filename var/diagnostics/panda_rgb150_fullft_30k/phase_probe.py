"""Replay expert-only diagnostic trials on the full FT 30k checkpoint without updating weights."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from lerobot.grad_project.training import train_panda_rgb_full as full

out = Path(__file__).resolve().parent
plan = json.loads((out.parent/'panda_rgb150_phase_checkpoints/plan.json').read_text())
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.37)
ds, starts, _ = full.pair.paired_dataset()
model = full.base.load_hybrid_checkpoint(full.RUN/'checkpoints/030000').eval()
pre, _ = full.base.make_smolvla_pre_post_processors(model.config, ds.meta.stats)
params = {n:p for n,p in model.named_parameters() if p.requires_grad}
groups = defaultdict(list)
for n,p in params.items():
    groups[full.group(n)].append(p)

path=out/'phase_trials.csv'
completed=set()
if path.exists():
    with path.open() as f:
        completed={(int(r['trial']),r['region']) for r in csv.DictReader(f)}
plan = [r for r in plan if r['region'] != 'whole' and (r['trial'],r['region']) not in completed]
pairs = [(starts[r['scenes']]+np.asarray(r['frames'])[:,None]).T for r in plan]
loader = iter(DataLoader(ds, batch_sampler=[v.tolist() for pair in pairs for v in pair],
                         num_workers=2, prefetch_factor=1))
with path.open('a',buffering=1) as f:
    w=csv.DictWriter(f,fieldnames=['trial','region',*full.GROUPS])
    if not completed:w.writeheader()
    for r in plan:
        for task in full.pair.TASKS:
            model.zero_grad(set_to_none=True)
            raw=next(loader)
            assert all(s==full.pair.PROMPTS[task] for s in raw['task'])
            b=pre(raw)
            torch.manual_seed(r[task+'_noise_seed'])
            noise=model.model.sample_noise((12,50,model.config.max_action_dim),'cuda')
            times=model.model.sample_time(12,'cuda')
            pad=b['action_is_pad']
            for i in range(0,12,2):
                cut=slice(i,i+2)
                sub={k:(v[cut] if isinstance(v,torch.Tensor) and v.ndim and v.shape[0]==12 else v) for k,v in b.items()}
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss,_=model(sub,noise=noise[cut],time=times[cut])
                (loss*((~pad[cut]).sum()/(~pad).sum().clamp_min(1))).backward()
            if task=='slot':slot={p:p.grad for p in params.values()}
        grams=full.measure_and_average(groups,slot)
        del slot
        row={g:d/max(math.sqrt(xx*yy),1e-30) for g,(d,xx,yy) in zip(full.GROUPS,grams,strict=True)}
        assert all(math.isfinite(v) for v in row.values())
        w.writerow(dict(trial=r['trial'],region=r['region'],**row))
