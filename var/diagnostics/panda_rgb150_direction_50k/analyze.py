"""Classify lateral targeting after verified transport. Inputs are unmodified rollout states."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent
COLORS=("red","yellow","green")
TASKS=("slot","stack")
def intervals(mask):
    edges=np.diff(np.r_[0,mask,0].astype(int))
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))

def collect(archive):
    data=np.load(archive)
    meta=json.loads(str(data["meta"]))
    pos=(data["pos"]-np.r_[meta["center"],meta["table_z"]+meta["half"][2]])*1000
    events=[]
    task=meta["task"]
    for i,color in enumerate(COLORS):
        p=pos[:,i]
        g=data["grasp"][:,i]
        h=data["contact"][:,i]
        cmd=data["command"]
        # Join short intermittent finger-sensor gaps, retain the actual last contact position.
        bouts=[]
        for a,b in intervals(h):
            if bouts and a-bouts[-1][1]<5:
                bouts[-1]=(bouts[-1][0],b)
            else:
                bouts.append((a,b))
        for a,b in bouts:
            lifted=np.flatnonzero(g[a:b] & (p[a:b,2]>20))
            if not lifted.size:
                continue
            start=a+lifted[0]
            ticks=np.arange(start,b)
            # ±70 mm in fore/aft includes an extra 30 mm on both sides of the board.
            # No lateral gate: a block reaching the wrong side remains in the sample.
            transported=(np.abs(p[ticks,0])<=70) & h[ticks]
            nominal_z=i*meta["half"][2]*2000 if task=="stack" else 0.
            falling=np.maximum.accumulate(p[ticks,2])-p[ticks,2]>=20
            recent_grasp=np.convolve(g[a:b].astype(int),np.ones(6),mode="full")[:b-a]>0
            low=transported & recent_grasp[ticks-a] & falling & (p[ticks,2]<=nominal_z+15)
            stage_times={}
            if np.any(low):
                stage_times["low_descent"]=int(ticks[low][0])
            # First sustained opening request while the block is at the receiving site.
            # Opening commands can briefly alternate sign during the release.
            negatives=(cmd<-.3).astype(int)
            sustained=np.convolve(np.pad(negatives,(0,4)),np.ones(5),mode="valid")>=3
            rising=negatives.astype(bool) & ~np.r_[False,negatives[:-1]].astype(bool)
            opening=transported & falling & recent_grasp[ticks-a] & rising[ticks] & sustained[ticks]
            if opening.any():
                tick=int(ticks[opening][0])
                label="opening" if p[tick,2]<=nominal_z+30 else "high_opening"
                stage_times[label]=tick
            end=b-1
            if transported[-1] and falling[-1] and len(p)-b>=5:
                recent=np.any(g[max(a,end-9):end+1])
                opened=np.any(cmd[max(a,end-5):end+2]<-.3)
                if not recent:
                    stage="late_contact_only"
                elif not opened:
                    stage="closed_loss"
                elif not low.any() or p[end,2]>nominal_z+30:
                    stage="early_release"
                else:
                    stage="release"
                stage_times[stage]=end
            for stage,t in stage_times.items():
                x,y,z=p[t].tolist()
                target_y=(i-1)*80 if task=="slot" else 0.
                region=int(np.searchsorted([-40,40],y))
                support=pos[t,i-1] if i and task=="stack" else None
                events.append(dict(seed=meta["seed"],task=task,color=color,stage=stage,step=t+1,
                                   seconds=round((t+1)/20,2),x_mm=round(x,2),y_mm=round(y,2),
                                   z_above_table_block_center_mm=round(z,2),target_y_mm=target_y,
                                   lateral_error_mm=round(y-target_y,2),region=("left","center","right")[region],
                                   wrong_region=region!=(i if task=="slot" else 1),
                                   toward_other_task_mm=round((y-target_y)*(-1 if (task=="slot" and i==2) or (task=="stack" and i==0) else 1),2) if i!=1 else None,
                                   support_y_mm=round(support[1],2) if support is not None else None,
                                   delta_to_support_y_mm=round(y-support[1],2) if support is not None else None))
    return meta,events

def main():
    rows=[]
    match=Counter()
    lifts=Counter()
    for f in sorted(OUT.glob('[0-9]*.npz')):
        if f.name.endswith(".partial.npz"):
            continue
        m,events=collect(f)
        for c in m['lifted']:
            lifts[m['task'],c]+=1
        rows.extend(events)
        for name,path in (("film",OUT.parent/"panda_rgb150_50k_rollout_recording"/(f.stem+".json")),
                          ("original",OUT.parent/"panda_rgb150_paired_50k/rows"/f"50000-{m['task']}-{m['seed']}.json")):
            orig=json.loads(path.read_text())
            match[name]+=all(m[k]==orig[k] for k in ("steps","lifted","placed_order","final_at_goal","success"))
        match["runs"]+=1
    if not rows:
        return
    with (OUT/"events.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("matches",dict(match))
    for t in TASKS:
        for c in COLORS:
            print(t,c,"lifted",lifts[t,c])
            for phase in ("low_descent","opening","high_opening","release","early_release","closed_loss","late_contact_only"):
                group=[r for r in rows if (r['task'],r['color'],r['stage'])==(t,c,phase)]
                first={}
                for r in group:
                    first.setdefault(r["seed"],r)
                if not group:
                    continue
                r=list(first.values())
                y=[d["lateral_error_mm"] for d in r]
                towards=[d["toward_other_task_mm"] for d in r if d["toward_other_task_mm"] is not None]
                print(phase,len(r),"/",len(group),"wrong",[d["seed"] for d in group if d["wrong_region"]],
                      "median/range",np.round([np.median(y),min(y),max(y)],1),"toward20",sum(k>=20 for k in towards),
                      "abs20",sum(abs(k)>=20 for k in y))
if __name__=="__main__":
    main()
