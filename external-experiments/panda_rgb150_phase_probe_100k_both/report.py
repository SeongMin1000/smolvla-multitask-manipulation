import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

out=Path(__file__).resolve().parent
stages=("grasp","lift_transport","transport_hover","place","release_rise","return")
colors=("red","yellow","green","mixed")
table=[]
for kind in ("full","expert"):
    with (out/(kind+".csv")).open() as f, (out/(kind+"_mixed.csv")).open() as g:
        rows=list(csv.DictReader(f))+list(csv.DictReader(g))
    expected={(t,c,s) for t in range(48) for c in colors for s in stages}
    assert len(rows)==len(expected) and {(int(r["trial"]),r["color"],r["stage"]) for r in rows}==expected
    for stage in stages:
        for color in colors:
            selected=[r for r in rows if r["color"]==color and r["stage"]==stage]
            for group in (("all","action","vlm") if kind=="full" else ("all",)):
                v=[float(r[group]) for r in selected]
                assert all(math.isfinite(a) and abs(a)<=1.00001 for a in v)
                n=sum(a<0 for a in v)
                table.append(dict(model=kind,stage=stage,color=color,params=group,negative=n,total=len(v),percent=round(100*n/len(v),2),median_cosine=round(median(v),6)))
    print(kind, [(s,[int(r["negative"]) for r in table if r["model"]==kind and r["stage"]==s and r["params"]=="all"]) for s in stages])
with (out/"summary.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)
plan=json.loads((out/"plan.json").read_text())
mixed=json.loads((out/"mixed_plan.json").read_text())
index={(r["trial"],r["color"],r["stage"]):r for r in plan}
for r in mixed:
    assert Counter(r["colors"])=={"red":4,"yellow":4,"green":4}
    for i,c in enumerate(r["colors"]):
        src=index[r["trial"],c,r["stage"]]
        assert r["frames"][i]==src["frames"][i] and r["scenes"]==src["scenes"]
