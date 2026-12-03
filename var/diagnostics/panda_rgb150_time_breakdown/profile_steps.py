import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from lerobot.grad_project.training import train_three_slot_off as trainer

root = Path('/mnt/sda1/lerobot_experiments/panda_rgb_shuffled_150_slot8_stack4/lerobot')
out = Path('var/diagnostics/panda_rgb150_time_breakdown')
micro = 12
mode=sys.argv[1]
blocks = 6

def batches(ds):
    starts = np.array([ds.meta.episodes[i]['dataset_from_index'] for i in range(150)]).reshape(75,2)
    for step in range(10+blocks*10):
        rng = np.random.default_rng([42,step])
        scenes = rng.integers(75,size=12)
        frames = rng.integers(1128,size=12)
        for t in range(2):
            indices = starts[scenes,t]+frames
            for chunk in np.split(indices,12//micro):
                yield chunk.tolist()

def main():
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(42)
    ds=trainer.LeRobotDataset('local/panda_rgb_shuffled_150',root=root,video_backend='pyav',
                             delta_timestamps={'action':[i/20 for i in range(50)]})
    loader=iter(DataLoader(ds,batch_sampler=batches(ds),num_workers=4,prefetch_factor=2))
    model,cfg,_=trainer.hybrid_model(expert_only=True)
    if mode == "lora":
        from peft import LoraConfig
        target_names = [name for name,module in model.named_modules()
                        if name.startswith("model.vlm_with_expert.lm_expert.layers.") and isinstance(module, torch.nn.Linear)]
        assert target_names
        model = model.wrap_with_peft(peft_config=LoraConfig(r=16,lora_alpha=16,lora_dropout=0.0,
                                                            target_modules=target_names,bias="none"))
        train_names = [name for name,p in model.named_parameters() if p.requires_grad]
        assert len(train_names)==2*len(target_names)
        assert all(".lm_expert.layers." in n and ".lora_" in n for n in train_names)
        print("Targets",len(target_names),"LoRA weights",sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)
    model.train()
    pre,_=trainer.make_smolvla_pre_post_processors(cfg,ds.meta.stats)
    ps=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(ps,lr=1e-4,betas=(.9,.95),weight_decay=.01)
    from collections import defaultdict
    totals=defaultdict(float)
    def stamp():
        torch.cuda.synchronize()
        return time.perf_counter()
    for step in range(40):
        values=defaultdict(float)
        t=stamp()
        opt.zero_grad(set_to_none=True)
        now=stamp();values["zero"]+=now-t;t=now
        losses=[]
        for task in range(2):
            raw=next(loader)
            now=stamp();values["data_wait"]+=now-t;t=now
            batch=pre(raw)
            now=stamp();values["preprocessing"]+=now-t;t=now
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss,_=model(batch)
            now=stamp();values["forward"]+=now-t;t=now
            (loss/2).backward()
            losses.append(float(loss.detach()))
            now=stamp();values["backward"]+=now-t;t=now
            if task==0:
                slot=torch.cat([p.grad.flatten() for p in ps])
                now=stamp();values["conflict"]+=now-t;t=now
        stack=torch.cat([p.grad.flatten() for p in ps]).sub_(slot)
        ns,nt=slot.norm(),stack.norm()
        cosine=float(torch.dot(slot,stack)/(ns*nt))
        assert np.isfinite(cosine)
        del slot,stack
        now=stamp();values["conflict"]+=now-t;t=now
        torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
        opt.step()
        now=stamp();values["optimizer_and_clip"]+=now-t
        if step>=10:
            for k,v in values.items():totals[k]+=v
    result=dict(mode=mode,measured=30,warmup=10,ms_per_step={k:1000*v/30 for k,v in totals.items()})
    (out/(mode+".json")).write_text(json.dumps(result,indent=2))
    print(result,flush=True)
if __name__=='__main__':main()
