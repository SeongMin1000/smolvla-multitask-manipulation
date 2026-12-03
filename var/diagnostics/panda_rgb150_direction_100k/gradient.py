"""Verify all online conflict flags and summarize the frozen-checkpoint comparisons."""
import csv
import json
from pathlib import Path

import numpy as np

out=Path(__file__).resolve().parent
run=Path("/mnt/sda1/lerobot_experiments/panda_rgb150_expert_only_100k_20261130")
cos=[]
with (run/"step_metrics.csv").open() as f:
    for i,row in enumerate(csv.DictReader(f),1):
        c=float(row["cosine"])
        assert i==int(row["step"]) and int(c<0)==int(row["conflict"]) and np.isfinite(c)
        cos.append(c)
assert len(cos)==100000
cos=np.asarray(cos)
n=int(np.sum(cos<0))
assert n==json.loads((run/"complete.json").read_text())["conflicts"]
with (out/"training_conflicts.csv").open("w") as f:
    w=csv.writer(f)
    w.writerow(["first_step","last_step","negative","percent","median_cosine","cumulative_negative"])
    for i in range(0,len(cos),10000):
        v=cos[i:i+10000]
        w.writerow([i+1,i+len(v),int(sum(v<0)),round(100*np.mean(v<0),3),round(np.median(v),5),int(sum(cos[:i+len(v)]<0))])

phase=out.parent/"panda_rgb150_phase_checkpoints"
plan={(r['trial'],r['region']):r for r in json.loads((phase/"plan.json").read_text())}
with (out/"matched_phase_conflicts.csv").open("w") as f:
    w=csv.writer(f)
    w.writerow(["step","region","negative","trials","median_cosine","lower_cosine_than_grasp"])
    for step in (5000,10000,30000,50000,60000,100000):
        with (phase/f"{step:06}"/"combined.csv").open() as batch_file:
            rows=list(csv.DictReader(batch_file))
        vals={}
        for row in rows:
            key=(int(row['trial']),row['region'])
            assert key not in vals
            assert all(json.loads(row[k])==plan[key][k] for k in ("scenes","frames"))
            vals[key]=float(row["cosine"])
        assert set(vals)==set(plan)
        for region in ("grasp","red","yellow","green_place","whole"):
            v=np.array([vals[i,region] for i in range(48)])
            g=np.array([vals[i,"grasp"] for i in range(48)])
            w.writerow([step,region,int(sum(v<0)),len(v),round(np.median(v),5),int(sum(v<g))])
