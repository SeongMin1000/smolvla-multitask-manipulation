"""Compare the recorded 60k rollouts with the original 50k rollouts and traced 50k placements."""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent
PREV=OUT.parent/"panda_rgb150_direction_50k"
sys.path.insert(0,str(PREV))
from analyze import COLORS, TASKS, collect

SEEDS=range(126,156)

def save(name,rows):
    with (OUT/name).open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def paired_p(gained,lost):
    n=gained+lost
    return min(1.,2*sum(math.comb(n,i) for i in range(min(gained,lost)+1))/2**n) if n else 1.

def outcomes(row):
    result={f"lift_{color}":color in row["lifted"] for color in COLORS}
    result.update({f"reach_{color}":color in row["placed_order"] for color in COLORS})
    result.update(all_lifted=len(row["lifted"])==3,all_final=all(row["final_at_goal"]),success=row["success"])
    return result

def summarize():
    rollouts=[]
    events={}
    for task in TASKS:
        for seed in SEEDS:
            meta,detected=collect(OUT/f"{seed}-{task}.npz")
            assert (meta["seed"],meta["task"],meta["checkpoint"])==(seed,task,60000)
            rollouts.append(meta)
            events.setdefault(60000,[]).extend(detected)
    with (PREV/"events.csv").open() as f:
        old=list(csv.DictReader(f))
    for r in old:
        r['seed']=int(r['seed'])
        r['wrong_region']=r['wrong_region']=='True'
        for k in ('y_mm','lateral_error_mm','delta_to_support_y_mm','toward_other_task_mm'):
            r[k]=float(r[k]) if r[k] else None
    events[50000]=old
    save("events.csv",events[60000])
    (OUT/"rollouts.json").write_text(json.dumps(rollouts,indent=2))
    baseline=OUT.parent/"panda_rgb150_paired_50k/rows"
    rollout_summary=[]
    for task in TASKS:
        group=[r for r in rollouts if r["task"]==task]
        for name in outcomes(group[0]):
            pairs=[(outcomes(json.loads((baseline/f"50000-{task}-{r['seed']}.json").read_text()))[name],outcomes(r)[name]) for r in group]
            old_count=sum(a for a,b in pairs)
            new_count=sum(b for a,b in pairs)
            gained=sum(b and not a for a,b in pairs)
            lost=sum(a and not b for a,b in pairs)
            rollout_summary.append(dict(task=task,metric=name,layouts=len(pairs),at_50k=old_count,at_60k=new_count,
                                        gained=gained,lost=lost,paired_exact_p=round(paired_p(gained,lost),5)))
    save("rollout_comparison.csv",rollout_summary)
    point_summary=[]
    comparisons=[]
    for stage in ("opening","release","low_descent"):
        for task in TASKS:
            for color in COLORS:
                groups={}
                for step,rows in sorted(events.items()):
                    unique={}
                    for r in rows:
                        if (r['stage'],r['task'],r['color'])==(stage,task,color):
                            unique.setdefault(r['seed'],r)
                    groups[step]=unique
                    if not unique:
                        continue
                    y=np.array([r['lateral_error_mm'] for r in unique.values()])
                    signed=[r['toward_other_task_mm'] for r in unique.values() if r['toward_other_task_mm'] is not None]
                    support=[r['delta_to_support_y_mm'] for r in unique.values() if r['delta_to_support_y_mm'] is not None]
                    point_summary.append(dict(stage=stage,task=task,color=color,step=step,n=len(y),left=int(sum(y<0)),right=int(sum(y>0)),
                                              median_y_error_mm=round(float(np.median(y)),2),min_mm=min(y),max_mm=max(y),
                                              toward_other_task=sum(v>0 for v in signed) if signed else None,
                                              median_toward_mm=round(float(np.median(signed)),2) if signed else None,
                                              wrong_zone=sum(r['wrong_region'] for r in unique.values()),
                                              median_support_error_y_mm=round(float(np.median(support)),2) if support else None,
                                              support_y_abs_over40=sum(abs(v)>40 for v in support) if support else None))
                common=sorted(groups[50000].keys() & groups[60000].keys())
                if common:
                    a=np.array([groups[50000][s]['lateral_error_mm'] for s in common])
                    b=np.array([groups[60000][s]['lateral_error_mm'] for s in common])
                    comparisons.append(dict(stage=stage,task=task,color=color,n=len(common),seeds=' '.join(map(str,common)),
                                            median_at_50k=round(float(np.median(a)),2),median_at_60k=round(float(np.median(b)),2),
                                            median_paired_change_mm=round(float(np.median(b-a)),2)))
    save("lateral_summary.csv",point_summary)
    save("paired_lateral.csv",comparisons)
    return events,rollout_summary

if __name__=="__main__":
    summarize()
