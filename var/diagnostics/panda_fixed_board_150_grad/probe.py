"""Audit pairwise gradients, retaining the original accumulation during early replay."""
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lerobot.grad_project.training import train_three_slot_off as train

OUT = Path(__file__).resolve().parent
RUN = Path('/mnt/sda1/lerobot_experiments/panda_fixed_board_150_expert_only_30k_20261130')
SPEC = json.loads((RUN/'run.json').read_text())
ROOT = Path(SPEC['dataset'])
SEED = SPEC['seed']
TASKS = tuple(SPEC['tasks'])


def loader_for(ds, start):
    return iter(DataLoader(ds, batch_sampler=train.batches(ds,start,TASKS), num_workers=4, prefetch_factor=2,
                           generator=torch.Generator().manual_seed(SEED)))


def measure(writer, ds, early):
    start, count = (0,40) if early else (1000,40)
    loader = loader_for(ds,start)
    if early:
        model,_,_ = train.hybrid_model(expert_only=True)
    else:
        model = train.load_hybrid_checkpoint(RUN/'checkpoints'/'030000')
    model.train()
    pre,_ = train.make_smolvla_pre_post_processors(model.config, ds.meta.stats)
    params = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == SPEC['trainable_params']
    opt = torch.optim.AdamW(params,lr=1e-4,betas=(.9,.95),weight_decay=.01) if early else None
    for i in range(1,count+1):
        if early:
            opt.param_groups[0]['lr']=1e-4*i/500
        else:
            torch.manual_seed(80000+i)
        model.zero_grad(set_to_none=True)
        vectors, losses = [], []
        prev = None
        for raw,batch in train.task_batches(loader,pre,TASKS):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss,_ = model(batch)
            (loss/3).backward()
            acc = torch.cat([p.grad.detach().flatten() for p in params])
            vectors.append(acc if prev is None else acc-prev)
            prev = acc
            losses.append(float(loss.detach()))
        norms = [v.norm() for v in vectors]
        cosines = [float(torch.dot(vectors[a],vectors[b]) / (norms[a]*norms[b])) for a,b in ((0,1),(0,2),(1,2))]
        assert all(-1.0001 <= c <= 1.0001 for c in cosines)
        norm = float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
        if early:
            opt.step()
        writer.writerow(['early_replay' if early else 'final_checkpoint',i,*cosines,*losses,norm])
    print('completed', 'early replay' if early else 'final checkpoint', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    ds = train.LeRobotDataset('local/panda_three_slots_fixed_board_150ep',root=ROOT,video_backend='pyav',
                              delta_timestamps={'action':[i/20 for i in range(50)]})
    with (OUT/'cosines.csv').open('w',buffering=1) as f:
        writer=csv.writer(f)
        writer.writerow(['stage','batch','left_center','left_right','center_right',*TASKS,'grad_norm'])
        measure(writer,ds,True)
        measure(writer,ds,False)
