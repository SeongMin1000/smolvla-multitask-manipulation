"""Matched held-in demonstration probes. No optimizer or updates."""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from lerobot.grad_project.training import train_panda_rgb_full as full

OUT = Path(__file__).resolve().parent
KIND = sys.argv[1]
assert KIND in ("expert", "full")
pair = full.pair
ds, starts, scenarios_path = pair.paired_dataset()
scenarios = json.loads(scenarios_path.read_text())
old = json.loads(Path("var/diagnostics/panda_rgb150_phase_checkpoints/plan.json").read_text())
old = {(r["trial"],r["region"]):r for r in old}
phases = ("grasp", "lift_transport", "transport_hover", "place", "release_rise", "return")
schedule = []
rng = np.random.default_rng(20261203)
for trial in range(48):
    scenes = old[trial,"grasp"]["scenes"]
    jitter = rng.integers(0,7,len(scenes))
    for color_idx,color in enumerate(("red","yellow","green")):
        for stage in phases:
            frames=[]
            for j,s in enumerate(scenes):
                placement = scenarios[2*s]["placements"][color_idx]
                p = placement["phases"]
                assert p == scenarios[2*s+1]["placements"][color_idx]["phases"]
                assert color == placement["color"]
                relative_grasp = old[trial,"grasp"]["frames"][j] - scenarios[2*s]["placements"][0]["phases"]["approach"]
                orig_place_key = ("red","yellow","green_place")[color_idx]
                frame = int({"grasp":p["approach"]+relative_grasp,
                         "lift_transport":p["lift"]+jitter[j],
                         "transport_hover":p["place"]-50-jitter[j],
                         "place":old[trial,orig_place_key]["frames"][j],
                         "release_rise":p["release_rise"]+jitter[j],
                         "return":p["return"]+jitter[j]*4}[stage])
                bound = {"grasp":p["transport"],"lift_transport":p["place"]-50,
                         "transport_hover":p["place"],"place":p["release_rise"],
                         "release_rise":p["return"]+30,"return":p["return"]+78}[stage]
                assert frame+50 <= bound
                frames.append(frame)
            schedule.append(dict(trial=trial,color=color,stage=stage,scenes=scenes,frames=frames))
mixed = "--mixed" in sys.argv[2:]
if mixed:
    lookup = {(r["trial"],r["stage"],r["color"]): r for r in schedule}
    schedule = []
    mixer = np.random.default_rng(202612031)
    for trial in range(48):
        colors = mixer.permutation(["red"]*4+["yellow"]*4+["green"]*4)
        for stage in phases:
            batch = lookup[trial,stage,"red"]
            frames = [lookup[trial,stage,color]["frames"][j] for j,color in enumerate(colors)]
            schedule.append(dict(trial=trial,stage=stage,color="mixed",scenes=batch["scenes"],
                                 frames=frames,colors=colors.tolist()))
if KIND == "full":
    (OUT/("mixed_plan.json" if mixed else "plan.json")).write_text(json.dumps(schedule,separators=(",",":")))
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.75)
model = full.base.load_hybrid_checkpoint((full.RUN if KIND=="full" else pair.RUN)/"checkpoints/100000").eval()
pre,_=full.base.make_smolvla_pre_post_processors(model.config,ds.meta.stats)
groups=defaultdict(list)
for n,p in model.named_parameters():
    if p.requires_grad:
        groups[full.group(n)].append(p)
assert set(groups)==(set(full.PARTS) if KIND=="full" else {"expert","projections"})
target=OUT/(KIND+("_mixed" if mixed else "")+".csv")
fields=["trial","color","stage","all","action","vlm"]
done=set()
if target.exists():
    with target.open() as fp:
        done={(int(r["trial"]),r["color"],r["stage"]) for r in csv.DictReader(fp)}
todo=[r for r in schedule if (r["trial"],r["color"],r["stage"]) not in done]
batches=[indices.tolist() for r in todo for indices in (starts[r["scenes"]]+np.asarray(r["frames"])[:,None]).T]
loader=iter(DataLoader(ds,batch_sampler=batches,num_workers=3,prefetch_factor=2))
def cosine(g):
    dot,aa,bb=g
    assert aa>0 and bb>0
    result=dot/math.sqrt(aa*bb)
    assert math.isfinite(result)
    return result

with target.open("a",buffering=1) as fp:
    w=csv.writer(fp)
    if not done: w.writerow(fields)
    for r in todo:
        for k,task in enumerate(pair.TASKS):
            model.zero_grad(set_to_none=True)
            raw=next(loader)
            assert len(raw["task"])==12 and all(t==pair.PROMPTS[task] for t in raw["task"])
            b=pre(raw)
            assert not b["action_is_pad"].any()
            torch.manual_seed(420000+2*r["trial"]+k)
            noise=model.model.sample_noise((12,50,model.config.max_action_dim),"cuda")
            times=model.model.sample_time(12,"cuda")
            for i in range(0,12,4):
                sl=slice(i,i+4)
                sub={key:(v[sl] if isinstance(v,torch.Tensor) and v.ndim and v.shape[0]==12 else v) for key,v in b.items()}
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss,_=model(sub,noise=noise[sl],time=times[sl])
                (loss/3).backward()
            if k==0:
                slot={p:p.grad for params in groups.values() for p in params}
        grams={}
        for group,params in groups.items():
            x=[slot[p] for p in params if slot[p] is not None]
            y=[p.grad for p in params if p.grad is not None]
            prod=[torch.dot(slot[p].flatten(),p.grad.flatten()) for p in params if slot[p] is not None and p.grad is not None]
            z=params[0].new_zeros(())
            grams[group]=torch.stack((torch.stack(prod).sum() if prod else z,
                                       torch.stack(torch._foreach_norm(x)).square().sum() if x else z,
                                       torch.stack(torch._foreach_norm(y)).square().sum() if y else z))
        action=grams["expert"]+grams["projections"]
        vlm=(grams["vision"]+grams["connector"]+grams["language"]) if KIND=="full" else None
        overall=action if vlm is None else action+vlm
        w.writerow([r["trial"],r["color"],r["stage"],cosine(overall.tolist()),cosine(action.tolist()),cosine(vlm.tolist()) if vlm is not None else ""])
        del slot
        if r["color"]=="green" and r["stage"]=="return":
            print("finished trial",r["trial"]+1,flush=True)
