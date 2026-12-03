"""Run frozen-checkpoint gradient probes with matched offline scenes, frames, and noise."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "panda_rgb150_color_descent_10k"))
import replay
from replay import probe

REGIONS = ("whole", "grasp", "red", "yellow", "green_place")
FIELDS = ("trial","region","scenes","frames","slot_loss","stack_loss","cosine")
STEP = int(sys.argv[1])
assert STEP in (5000,10000,30000,50000,60000,100000)
dest = OUT / f"{STEP:06}"
dest.mkdir(exist_ok=True)
old = {}
aliases = {"green":"green_place"}

def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

if STEP in (5000,10000):
    sources = (replay.GREEN, replay.COLOR) if STEP==5000 else (replay.OUT,)
    for source in sources:
        for row in read_rows(source/"batches.csv"):
            region=aliases.get(row["region"],row["region"])
            if region in REGIONS:
                old[int(row["trial"]),region]=dict(row,region=region)
    assert len(old)==4*probe.TRIALS

def plan(ds):
    full,bounds=replay.make_plan(ds)
    existing={(trial,region):entry for entry in full for trial,region in [entry[:2]]}
    scenarios=json.loads((probe.ROOT/"meta/scenarios.json").read_text())
    starts=np.array([ep["dataset_from_index"] for ep in ds.meta.episodes]).reshape(-1,2)
    selected=[]
    schedule=[]
    rng=np.random.default_rng(20261130)
    for trial in range(probe.TRIALS):
        scenes=existing[trial,"whole"][2]
        p=[scenarios[2*s]["placements"][0]["phases"] for s in scenes]
        assert all(ph==scenarios[2*s+1]["placements"][0]["phases"] and
                   scenarios[2*s]["placements"][0]["color"]=="red" for s,ph in zip(scenes,p,strict=True))
        # Every 50-action chunk spans red grasp descent, closure and lift onset; excludes transport.
        first=np.array([max(ph["approach"],ph["lift"]-49) for ph in p])
        last=np.array([min(ph["descend_grasp"],ph["transport"]-50) for ph in p])
        grasp_frames=rng.integers(first,last+1)
        for region in REGIONS:
            if region=="grasp":
                frames=grasp_frames.tolist()
                pair=(starts[scenes]+grasp_frames[:,None]).T.tolist()
                entry=(trial,region,scenes,frames,pair)
            else:
                entry=existing[trial,region]
            _,_,ss,ff,_=entry
            assert ss==scenes
            if region in ("red","yellow","green_place"):
                c={"red":0,"yellow":1,"green_place":2}[region]
                for scene,frame in zip(ss,ff,strict=True):
                    for task in (0,1):
                        phase=scenarios[2*scene+task]["placements"][c]["phases"]
                        assert phase["place"]<=frame and frame+49<phase["release_rise"]
            schedule.append(dict(trial=trial,region=region,scenes=ss,frames=ff,slot_noise_seed=420000+2*trial,stack_noise_seed=420001+2*trial))
            if (trial,region) in old:
                row=old[trial,region]
                assert ss==json.loads(row["scenes"]) and ff==json.loads(row["frames"])
            else:
                selected.append(entry)
    manifest=OUT/"plan.json"
    body=json.dumps(schedule,separators=(",",":"))
    if manifest.exists():
        assert manifest.read_text()==body
    else:
        manifest.write_text(body)
    return selected,bounds

probe.CHECKPOINT=probe.RUN/"checkpoints"/f"{STEP:06}"
probe.OUT=dest
probe.REGIONS=("grasp",) if old else REGIONS
probe.make_plan=plan
probe.main()
all_rows=dict(old)
for r in read_rows(dest/"batches.csv"):
    k=int(r["trial"]),r["region"]
    assert k not in all_rows
    all_rows[k]=r
assert set(all_rows)=={(t,g) for t in range(48) for g in REGIONS}
tmp=dest/"combined.tmp"
with tmp.open("w") as f:
    w=csv.DictWriter(f,fieldnames=FIELDS)
    w.writeheader()
    w.writerows(all_rows[k] for k in sorted(all_rows))
tmp.replace(dest/"combined.csv")
