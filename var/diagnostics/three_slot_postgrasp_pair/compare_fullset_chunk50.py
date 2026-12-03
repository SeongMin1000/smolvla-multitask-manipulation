"""Summarize the paired chunk-interval evaluations using the original terminal score."""
import csv
import json
from pathlib import Path
from statistics import mean, median
from collections import Counter

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/"var/custom_goal_pair/three_slot_25layouts_75ep_20261123/goal_xy_experiment/model/final_test/episodes.csv"
OUT=Path(__file__).resolve().parent/"fullset_chunk50"

def read(path):
    with path.open() as f:
        rows=list(csv.DictReader(f))
        keyed={(int(r["layout_id"]),r["task"]):r for r in rows}
        assert len(rows)==len(keyed)==75
        return keyed

def aggregate(rows):
    xy=[float(r["xy_error_mm"]) for r in rows]
    return dict(n=len(rows),lifted=sum(r["lifted"]=="True" for r in rows),
                placed=sum(r["placed"]=="True" for r in rows),
                complete=sum(r["success"]=="True" for r in rows),
                placed_return_failed=sum(r["placed"]=="True" and r["success"]=="False" for r in rows),
                xy_mean_mm=mean(xy),xy_median_mm=median(xy),xy_ge20=sum(v>=20 for v in xy),xy_ge30=sum(v>=30 for v in xy),
                wrong_slot=sum(bool(r["actual_slot"]) and r["actual_slot"]!=r["task"] for r in rows),
                failures=dict(Counter(r["failure"] for r in rows if r["failure"])))

def main():
    arms={"original10":read(BASE),"full50":read(OUT/"full50.csv"),"after160":read(OUT/"after160.csv")}
    baseline=arms["original10"]
    for rows in arms.values():
        assert rows.keys()==baseline.keys()
        for k,r in rows.items():
            assert all(r[field]==baseline[k][field] for field in ("seed","initial_sha256","prompt"))
    shared_lifts=[k for k in baseline if all(d[k]["lifted"]=="True" for d in arms.values())]
    summary={};pairs={}
    for arm,d in arms.items():
        summary[arm]={}
        for name,records in [("all",list(d.values())),("lifted_in_all_three",[d[k] for k in shared_lifts]),("other23",[r for k,r in d.items() if k[0] not in (19,21)]),
                             *((t,[r for (_,s),r in d.items() if s==t]) for t in ("left","center","right"))]:
            summary[arm][name]=aggregate(records)
        if arm=="after160":
            summary[arm]["already_lifted_at_160"]=sum(r["lifted_before_switch"]=="True" for r in d.values())
        if arm!="original10":
            summary[arm]["ever_placed"]=sum(bool(r["first_placed"]) for r in d.values())
            pairs[arm]={}
            for sub,keys in (("all",list(d)),("other23",[k for k in d if k[0] not in (19,21)])):
                pairs[arm][sub]={f:dict(gained=sum(baseline[k][f]=="False" and d[k][f]=="True" for k in keys),
                                        lost=sum(baseline[k][f]=="True" and d[k][f]=="False" for k in keys)) for f in ("placed","success")}
    fields=("lifted","placed","success","actual_slot","failure","xy_error_mm","lateral_mm","home_error_mm","steps")
    with (OUT/"paired.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow(["layout_id","task","seed"]+[f"{arm}_{field}" for arm in arms for field in fields])
        for (i,t),r in baseline.items():
            out.writerow([i,t,r["seed"]]+[data[i,t][field] for data in arms.values() for field in fields])
    (OUT/"summary.json").write_text(json.dumps(dict(arms=summary,paired=pairs),indent=2))
    for arm in arms:
        print(arm,summary[arm]["all"],[(t,summary[arm][t]["placed"],summary[arm][t]["complete"]) for t in ("left","center","right")])
    print(pairs)
if __name__=="__main__":main()
