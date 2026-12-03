import csv, hashlib, json
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
root=out.parent
flags={}
for name,run in [("expert","panda_rgb150_expert_only_100k_20261130"),("full","panda_rgb150_full_ft_100k_20261201")]:
    f=root/run
    cfg=json.loads((f/"run.json").read_text())
    assert cfg["seed"]==42 and cfg["slot"]==cfg["stack"]==12
    data=(Path(cfg["dataset"])/"meta/scenarios.json").read_bytes()
    assert hashlib.sha256(data).hexdigest()==cfg["scenarios_sha256"]
    with (f/"step_metrics.csv").open() as fp:
        rows=csv.DictReader(fp)
        vs=[]
        for step,r in enumerate(rows,1):
            assert step==int(r["step"])
            c=float(r["cosine" if name=="expert" else "all_cosine"])
            flag=int(r["conflict" if name=="expert" else "all_conflict"])
            assert np.isfinite(c) and int(c<0)==flag
            vs.append(flag)
    flags[name]=np.asarray(vs)
    assert len(vs)==100000
scenes=json.loads(data)
assert len(scenes)==150 and all(v["frames"]==1128 for v in scenes)
p=[t["phases"] for t in scenes[0]["placements"]]
assert all([t["phases"] for t in s["placements"]]==p for s in scenes)
frames=np.empty((100000,12),dtype=np.int16)
for step in range(1,100001):
    r=np.random.default_rng([42,step])
    r.integers(75,size=12)
    frames[step-1]=r.integers(1128,size=12)
masks={"input_during_descent":np.logical_or.reduce([(frames>=v["place"])&(frames<v["settle"]) for v in p]).any(axis=1),
       "full_chunk_inside_descent_and_settle":np.logical_or.reduce([(frames>=v["place"])&(frames+49<v["release_rise"]) for v in p]).any(axis=1)}
with (out/"online_exposure.csv").open("w") as fp:
    w=csv.writer(fp)
    w.writerow(["model","first","last","criterion","present","updates","negative","percent"])
    for name,v in flags.items():
        for a,b in [(1,100000),(90001,100000)]:
            for m,yes in masks.items():
                for status in (False,True):
                    values=v[a-1:b][yes[a-1:b]==status]
                    row=[name,a,b,m,status,len(values),int(values.sum()),round(100*values.mean(),3)]
                    w.writerow(row)
                    print(*row)
