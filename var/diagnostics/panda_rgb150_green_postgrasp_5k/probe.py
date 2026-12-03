"""Compare full-episode and post-grasp gradients on the same RGB layout draws."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from lerobot.grad_project.training import train_three_slot_off as base

OUT = Path(__file__).resolve().parent
RUN = Path("/mnt/sda1/lerobot_experiments/panda_rgb150_expert_only_100k_20261130")
ROOT = Path(json.loads((RUN / "run.json").read_text())["dataset"])
CHECKPOINT = RUN / "checkpoints" / "005000"
REGIONS = ("whole", "green_after_grasp", "green_place")
TRIALS = 48

def make_plan(ds):
    scenarios = json.loads((ROOT / "meta/scenarios.json").read_text())
    starts = np.array([ep["dataset_from_index"] for ep in ds.meta.episodes]).reshape(-1, 2)
    phases = [row["placements"][-1]["phases"] for row in scenarios]
    assert all(row["placements"][-1]["color"] == "green" for row in scenarios)
    assert phases[::2] == phases[1::2]
    bounds = [(p["lift"], p["place"], p["release_rise"]) for p in phases[::2]]
    lo, place, release = np.asarray(bounds).T
    rng = np.random.default_rng(63819)
    plan = []
    for trial in range(TRIALS):
        scenes = rng.integers(len(starts), size=12)
        for region in REGIONS:
            if region == "whole":
                frames = rng.integers(1128, size=12)
            else:
                first = (lo if region == "green_after_grasp" else place)[scenes]
                frames = rng.integers(first, release[scenes]-50+1)
                assert np.all(frames+49 < release[scenes])
            indices = (starts[scenes]+frames[:,None]).T.tolist()
            plan.append((trial, region, scenes.tolist(), frames.tolist(), indices))
    return plan, sorted(set(bounds))

def main():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.43)
    ds = base.LeRobotDataset("local/panda_rgb_shuffled_150", root=ROOT, video_backend="pyav",
                                   delta_timestamps={"action":[i/20 for i in range(50)]})
    scenarios = json.loads((ROOT / "meta/scenarios.json").read_text())
    prompts = {s["task"]: s["prompt"] for s in scenarios}
    plan,bounds = make_plan(ds)
    batches = [batch for *_, pair in plan for batch in pair]
    loader = iter(DataLoader(ds,batch_sampler=batches,num_workers=3,prefetch_factor=1))
    policy = base.load_hybrid_checkpoint(CHECKPOINT).train()
    pre,_ = base.make_smolvla_pre_post_processors(policy.config,ds.meta.stats)
    params = [p for p in policy.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params)==99880992
    results = {region:[] for region in REGIONS}
    with (OUT/"batches.csv").open("w",buffering=1) as f:
        w = csv.writer(f)
        w.writerow(["trial","region","scenes","frames","slot_loss","stack_loss","cosine"])
        for trial,region,scenes,frames,_ in plan:
            vectors,losses = [],[]
            for t,task in enumerate(("slot","stack")):
                batch = next(loader)
                assert all(x == prompts[task] for x in batch["task"])
                policy.zero_grad(set_to_none=True)
                torch.manual_seed(420000+2*trial+t)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss,_ = policy(pre(batch))
                loss.backward()
                vectors.append(torch.cat([p.grad.detach().flatten() for p in params]))
                losses.append(loss.item())
            a,b = vectors
            cosine = (a.dot(b)/(a.norm()*b.norm())).item()
            assert np.isfinite(cosine)
            results[region].append(cosine)
            w.writerow([trial,region,json.dumps(scenes),json.dumps(frames),*losses,cosine])
            del a,b,vectors
            if (trial+1)%12==0 and region==REGIONS[-1]:
                print("completed repeats",trial+1,flush=True)
    summary = {k:dict(batches=len(v),negative=sum(x<0 for x in v),median=float(np.median(v)),min=min(v),max=max(v)) for k,v in results.items()}
    output = dict(checkpoint=str(CHECKPOINT),green_lift_place_release=bounds,results=summary)
    (OUT/"summary.json").write_text(json.dumps(output,indent=2))
    print(output,flush=True)

if __name__ == "__main__":
    main()
