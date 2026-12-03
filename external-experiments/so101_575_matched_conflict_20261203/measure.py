import csv, json, math, os, sys, time
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.collate import lerobot_collate_fn
from lerobot.policies.factory import make_pre_post_processors
sys.path.insert(0,str(Path.cwd()/"project/scripts/tools"))
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
out=Path(__file__).resolve().parent
meta=json.loads(Path("var/research/task1_slot_interference_plan_20261017/manifest.json").read_text())
root=Path(meta["data_root"])
ann=json.loads((root/"meta/rwfm_learn_segments.json").read_text())["episodes"]
ep=pd.read_parquet(root/"meta/episodes",columns=["episode_index","dataset_from_index","length","tasks"]).set_index("episode_index").sort_index().loc[:574]
assert len(ep)==575 and ep.length.sum()==932830
colors=["Red","Yellow","Wood","Green","Blue"]
pool=defaultdict(dict)
taskids={}
for row in meta["plan"]:
    for task in ("Task1","Task2"):
        color=row["color"]; ci=colors.index(color)
        for c in row[task]:
            e=c["episode"]; assert e<575
            start=int(ep.loc[e,"dataset_from_index"])
            assert start+c["frame"]==c["index"]
            cy=ann[str(e)]["cycles"][ci]; close=cy["close_frame"];transport=cy["mask_start_frame"]; rel=c["release_frame"]
            if transport+49>=rel or rel-49<=close or close-30<0 or rel+50>=ep.loc[e,"length"]: continue
            if ci<4 and rel+50>ann[str(e)]["cycles"][ci+1]["close_frame"]:continue
            pool[task,color][e]=(start,close,transport,rel)
            taskids[task]=ep.loc[e,"tasks"][0]
assert len(set(taskids.values()))==2
stages=["random","grasp","transport","before_open","after_open"]
schedule=[]
for t in range(48):
    rng=np.random.default_rng(20261203+t)
    slots=colors*2+[colors[(2*t)%5],colors[(2*t+1)%5]]
    rng.shuffle(slots)
    batches={s:[] for s in stages}
    for task in ("Task1","Task2"):
        bycolor={color:iter(rng.choice(sorted(pool[task,color]),slots.count(color),replace=False).tolist()) for color in colors}
        indices={s:[] for s in stages}
        for color in slots:
            e=next(bycolor[color]);start,close,transport,rel=pool[task,color][e]
            for s,frame in (("grasp",close-30),("transport",transport),("before_open",rel-49),("after_open",rel+1)):
                indices[s].append(start+frame)
        subset=ep[ep.tasks.map(lambda v:v[0]==taskids[task])]
        sizes=(subset.length-49).to_numpy()
        ids=rng.integers(int(sizes.sum()),size=12)
        cum=np.r_[0,sizes.cumsum()]; ii=np.searchsorted(cum[1:],ids,side="right")
        indices["random"]=(subset.dataset_from_index.to_numpy()[ii]+ids-cum[ii]).tolist()
        for s in stages:batches[s].append(indices[s])
    for s in stages:schedule.append(dict(trial=t,stage=s,pair=batches[s],colors=slots))
def save(name,obj):
    p=out/name;v=json.dumps(obj,indent=1)
    if p.exists():assert p.read_text()==v
    else:p.write_text(v)
save("plan.json",schedule)
save("protocol.json",dict(inputs=str(root),task_counts=Counter(ep.tasks.map(lambda v:v[0])),stages=stages,eligible={str(k):len(v) for k,v in pool.items()},weights="frozen FP32, BF16 autocast, no image augmentation",noise="independent slot/stack, constant across stage and checkpoints",trials=48,per_task=12))
torch.set_num_threads(2)
ds=LeRobotDataset("eslab1234/"+root.name,root=root,delta_timestamps={"action":[i/30 for i in range(50)]},return_uint8=True,video_backend="pyav")
ckbase=Path("outputs/train/smolvla_multitask_5blocks_v3_575ep_fullft_b16_300k/checkpoints")
models={}
for step in (285000,300000):
    ck=ckbase/str(step)/"pretrained_model"
    m=load_policy_preserving_checkpoint_dtype(ck,"cuda").float().eval()
    pre,_=make_pre_post_processors(policy_cfg=m.config,pretrained_path=str(ck))
    gr=defaultdict(list)
    for name,p in m.named_parameters():
        if p.requires_grad:
            k="vlm" if name.startswith("model.vlm_with_expert.vlm.") else "action"
            gr[k].append(p)
    assert set(gr)=={"action","vlm"} and sum(p.numel() for pp in gr.values() for p in pp)==402737376
    models[step]=(m,pre,gr)
target=out/"results.csv"; done=set()
if target.exists():
    with target.open() as f:done={(int(r["trial"]),r["stage"],int(r["checkpoint"])) for r in csv.DictReader(f)}
todo=[r for r in schedule if any((r["trial"],r["stage"],k) not in done for k in models)]
loader=iter(DataLoader(ds,batch_sampler=[b for r in todo for b in r["pair"]],collate_fn=lerobot_collate_fn,num_workers=4,prefetch_factor=1))
keys=["checkpoint","trial","stage","group","dot","slot_norm","stack_norm","cosine"]
with target.open("a",buffering=1) as f:
    w=csv.writer(f)
    if not done:w.writerow(keys)
    for r in todo:
        raws=[next(loader),next(loader)]
        for k,(task,b) in enumerate(zip(("Task1","Task2"),raws)):
            assert all(t==taskids[task] for t in b["task"])
            assert b["index"].tolist()==r["pair"][k]
            for cam in ("top","wrist"):
                key="observation.images."+cam
                assert b[key].dtype==torch.uint8
                b[key]=b[key].float()/255
        for step,(m,pre,groups) in models.items():
            if (r["trial"],r["stage"],step) in done:continue
            for k,raw in enumerate(raws):
                m.zero_grad(set_to_none=True)
                b=pre(dict(raw));b={key:(v.cuda() if torch.is_tensor(v) else v) for key,v in b.items()}
                assert not b["action_is_pad"].any()
                torch.manual_seed(420000+2*r["trial"]+k)
                noise=m.model.sample_noise((12,50,m.config.max_action_dim),"cuda");times=m.model.sample_time(12,"cuda")
                for i in range(0,12,4):
                    sl=slice(i,i+4); sub={key:(v[sl] if torch.is_tensor(v) and v.ndim and v.size(0)==12 else v) for key,v in b.items()}
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        loss,_=m(sub,noise=noise[sl],time=times[sl])
                    (loss/3).backward()
                if k==0:slot={p:p.grad for ps in groups.values() for p in ps}
            grams={}
            for group,ps in groups.items():
                xs=[slot[p] for p in ps if slot[p] is not None]; ys=[p.grad for p in ps if p.grad is not None]
                dots=[torch.dot(slot[p].flatten(),p.grad.flatten()) for p in ps if slot[p] is not None and p.grad is not None]
                grams[group]=torch.stack([torch.stack(dots).sum(),torch.stack(torch._foreach_norm(xs)).square().sum(),torch.stack(torch._foreach_norm(ys)).square().sum()])
            grams["all"]=grams["vlm"]+grams["action"]
            for group,v in grams.items():
                dot,aa,bb=v.tolist();a,b=math.sqrt(aa),math.sqrt(bb);c=dot/(a*b)
                assert math.isfinite(c) and abs(c)<=1.00001
                w.writerow([step,r["trial"],r["stage"],group,dot,a,b,c])
            del slot
            m.zero_grad(set_to_none=True)
        if r["stage"]==stages[-1]: print("completed trial",r["trial"]+1,flush=True)
