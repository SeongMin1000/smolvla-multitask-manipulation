"""Summarize matched rollouts, without pooling the two tasks as independent seeds."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COLORS = ("red", "yellow", "green")
TASKS = ("slot", "stack")
SEEDS = range(126,156)

def marks(row):
    m = {"success": row["success"], "all_lifted": set(row["lifted"])==set(COLORS),
         "all_at_goal_end": all(row["final_at_goal"])}
    for i,c in enumerate(COLORS):
        m[f"lift_{c}"] = c in row["lifted"]
        m[f"reach_{c}"] = c in row["placed_order"]
        m[f"final_{c}"] = row["final_at_goal"][i]
    return m

def paired_p(gained,lost):
    n=gained+lost
    return min(1.0, 2*sum(math.comb(n,k) for k in range(min(gained,lost)+1))/2**n)

def main():
    data = {}
    flat = []
    for f in sorted((ROOT/"rows").glob("*.json")):
        row = json.loads(f.read_text())
        key=row["checkpoint"],row["task"],row["seed"]
        assert key not in data and 0<row["steps"]<=1800
        data[key]=marks(row)
        flat.append(row)
    assert len(data)==120 and all((c,t,s) in data for s in SEEDS for t in TASKS for c in (10000,30000))
    summary=[]
    for task in TASKS:
        pairs=[(data[10000,task,seed],data[30000,task,seed]) for seed in SEEDS]
        for name in pairs[0][0]:
            both=sum(a[name] and b[name] for a,b in pairs)
            gained=sum(not a[name] and b[name] for a,b in pairs)
            lost=sum(a[name] and not b[name] for a,b in pairs)
            summary.append(dict(task=task,outcome=name,layouts=len(pairs),at_10k=both+lost,
                                at_30k=both+gained,both=both,gained=gained,lost=lost,
                                neither=len(pairs)-both-gained-lost,paired_exact_p=round(paired_p(gained,lost),8)))
    for filename,rows in (("paired_summary.csv",summary),("rollouts.csv",flat)):
        with (ROOT/filename).open("w",newline="") as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
    print((ROOT/"paired_summary.csv").read_text())

if __name__=="__main__":main()
