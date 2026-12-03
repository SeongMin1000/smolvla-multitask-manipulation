"""Compare rollout outcomes for identical unseen layout seeds and measure lateral error at opening."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

here=Path(__file__).resolve().parent
prev=here.parent/"panda_rgb150_direction_60k"
sys.path.insert(0,str(prev))
from summarize import COLORS,TASKS,SEEDS,collect,outcomes,paired_p

def write_csv(name,rows):
    with (here/name).open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def read_csv(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def compare():
    latest=[]
    events=[]
    for task in TASKS:
        for s in SEEDS:
            m,es=collect(here/f"{s}-{task}.npz")
            assert (m["checkpoint"],m["task"],m["seed"])==(100000,task,s)
            latest.append(m)
            events.extend(es)
    (here/"rollouts.json").write_text(json.dumps(latest,indent=2))
    write_csv("events.csv",events)
    runs={60000:json.loads((prev/"rollouts.json").read_text()),100000:latest}
    for step in (10000,30000,50000):
        name="panda_rgb150_paired_50k" if step==50000 else "panda_rgb150_paired_10k_30k_30layouts"
        runs[step]=[json.loads((here.parent/name/"rows"/f"{step}-{t}-{s}.json").read_text()) for t in TASKS for s in SEEDS]
    totals=[]; pairs=[]
    by_seed={}
    for step,rows in sorted(runs.items()):
        flags={(r["task"],r["seed"]):outcomes(r) for r in rows}
        assert set(flags)=={(t,s) for t in TASKS for s in SEEDS} and len(rows)==60
        by_seed[step]=flags
        for task in (*TASKS,"all"):
            group=[v for (t,_),v in flags.items() if task=="all" or task==t]
            totals.append(dict(step=step,task=task,rollouts=len(group),**{k:sum(f[k] for f in group) for k in group[0]}))
    layout_results=[]
    for step,flags in sorted(by_seed.items()):
        for s in SEEDS:
            a=flags['slot',s]['success']
            b=flags['stack',s]['success']
            layout_results.append(dict(step=step,seed=s,slot_success=int(a),stack_success=int(b),both=int(a and b)))
    write_csv("layout_results.csv",layout_results)
    for older in (50000,60000):
        for t in TASKS:
            for metric in ("success","lift_red","lift_yellow","lift_green","all_lifted","all_final"):
                a=np.array([by_seed[older][t,s][metric] for s in SEEDS])
                b=np.array([by_seed[100000][t,s][metric] for s in SEEDS])
                gained=int(sum(~a&b));lost=int(sum(a&~b))
                pairs.append(dict(comparator=older,task=t,metric=metric,both=int(sum(a&b)),gained=gained,lost=lost,
                                  neither=int(sum(~a&~b)),p_exact=round(paired_p(gained,lost),6)))
    write_csv("rollout_summary.csv",totals)
    write_csv("paired_rollouts.csv",pairs)
    points={}
    for step,group in ((50000,read_csv(here.parent/"panda_rgb150_direction_50k/events.csv")),
                       (60000,read_csv(prev/"events.csv")),(100000,events)):
        points[step]={}
        for e in group:
            key=(e["stage"],e["task"],e["color"],int(e["seed"]))
            points[step].setdefault(key,e)
    lateral=[]
    matched=[]
    for stage in ("opening","release","low_descent"):
        for t in TASKS:
            for c in COLORS:
                groups={}
                for step,index in points.items():
                    group={s:e for (stage_,t_,c_,s),e in index.items() if (stage_,t_,c_)==(stage,t,c)}
                    groups[step]=group
                    if not group:continue
                    err=np.array([float(r['lateral_error_mm']) for r in group.values()])
                    toward=[float(r['toward_other_task_mm']) for r in group.values() if r['toward_other_task_mm'] not in (None,'')]
                    support=[float(r['delta_to_support_y_mm']) for r in group.values() if r['delta_to_support_y_mm'] not in (None,'')]
                    lateral.append(dict(stage=stage,step=step,task=t,color=c,n=len(group),left=int(sum(err<0)),right=int(sum(err>0)),
                                        median_error_mm=round(float(np.median(err)),2),min_error_mm=float(min(err)),max_error_mm=float(max(err)),
                                        toward=sum(v>0 for v in toward) if toward else None,
                                        wrong=sum(str(r['wrong_region'])=='True' for r in group.values()),
                                        support_y_abs_over40=sum(abs(a)>40 for a in support) if support else None))
                for older in (50000,60000):
                    a,b=groups[older],groups[100000]
                    common=sorted(set(a)&set(b))
                    if not common:continue
                    x=np.array([float(a[s]['lateral_error_mm']) for s in common])
                    y=np.array([float(b[s]['lateral_error_mm']) for s in common])
                    matched.append(dict(stage=stage,earlier=older,task=t,color=c,n=len(common),seeds=" ".join(map(str,common)),
                                        median_earlier=round(float(np.median(x)),2),median_100k=round(float(np.median(y)),2),
                                        median_change=round(float(np.median(y-x)),2)))
    write_csv("lateral_summary.csv",lateral)
    write_csv("matched_lateral.csv",matched)

if __name__=="__main__":
    compare()
