"""Summarize the paired 2x2 crossover. Positive effects mean less error with MoE."""
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent / "phase_swap_all"
TASKS = ("left", "center", "right")
MODES = ("vanilla","moe")
CONDITIONS = tuple(product(MODES, repeat=2))
LABELS = ("VV","VM","MV","MM")


def save_csv(name, rows):
    with (ROOT / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def effects(x):
    vv,vm,mv,mm = x.T
    return ((vv-mv+vm-mm)/2).T, ((vv-vm+mv-mm)/2).T


def report(ids, data, cohort):
    rows = [[data[i,t,p,s] for p,s in CONDITIONS] for i in ids for t in TASKS]
    n = len(ids)
    def values(key):
        return np.asarray([[v[key] for v in row] for row in rows]).reshape(n,3,4)
    def overview(selected):
        return dict(zip(LABELS,selected.mean(axis=(0,1)).tolist(), strict=True))
    xy = values("xy_error_mm")
    lateral = abs(values("lateral_mm"))
    placed = values("placed")
    complete = values("success")
    prefix,suffix = effects(xy)
    assert np.allclose(prefix+suffix, xy[:,:,0]-xy[:,:,3])
    layout_rows = []
    for j, lid in enumerate(ids):
        record = dict(cohort=cohort,layout_id=lid)
        for field, a in (("mean_xy_mm",xy),("placed_of_3",placed),("complete_of_3",complete)):
            for k,lbl in enumerate(LABELS):
                v = a[j,:,k]
                record[f"{lbl}_{field}"] = float(v.mean()) if field.endswith("mm") else int(v.sum())
        record.update(early_moe_gain_mm=float(prefix[j].mean()),late_moe_gain_mm=float(suffix[j].mean()),
                      native_gain_mm=float((xy[j,:,0]-xy[j,:,3]).mean()))
        layout_rows.append(record)
    rng = np.random.default_rng(20261126)
    ix = rng.integers(n, size=(50000,n))
    def quantify(a):
        a = a.mean(1)
        return dict(mean=float(a.mean()),layout_median=float(np.median(a)),
                    ci95=np.quantile(a[ix].mean(1),[.025,.975]).tolist(),
                    layouts_moe_better=int((a>0).sum()))
    individual = []
    for k,r in enumerate(rows):
        lid,t=r[0]["layout_id"],r[0]["task"]
        assert len({v["initial"] for v in r})==1
        assert r[0]["at_cut"]==r[1]["at_cut"] and r[2]["at_cut"]==r[3]["at_cut"]
        for name,v in zip(LABELS,r,strict=True):
            h=v["at_cut"]
            individual.append(dict(cohort=cohort,layout_id=lid,task=t,condition=name,
                early=v["prefix"],late=v["suffix"],seed=v["seed"],steps=v["steps"],
                lifted=v["lifted"],placed=v["placed"],complete=v["success"],failure=v["failure"],
                final_slot=v["actual_slot"],xy_error_mm=v["xy_error_mm"],lateral_mm=v["lateral_mm"],
                holding_at_210=h["holding"],block_height_above_rest_mm=h["dz_mm"],
                hover_dx_mm=h["hover_center_xy_mm"][0],hover_dy_mm=h["hover_center_xy_mm"][1],
                hover_distance_mm=float(np.linalg.norm(h["hover_center_xy_mm"])),
                reference_native_xy_mm=v.get("reference_xy_mm"),state_hash_at_210=h["physics"]))
    def entry(prefix):
        records=[r for r in individual if r["early"]==prefix and r["late"]==prefix]
        distance=np.array([r["hover_distance_mm"] for r in records])
        orig = [r[0 if prefix=="vanilla" else 3] for r in rows]
        drift = np.array([abs(r["xy_error_mm"]-r["reference_xy_mm"]) for r in orig])
        return dict(held=sum(v["holding_at_210"] for v in records),mean_distance_mm=float(distance.mean()),
                    median_distance_mm=float(np.median(distance)),within_10mm=int((distance<=10).sum()),
                    native_replay_mae_mm=float(drift.mean()),native_replay_max_mm=float(drift.max()),
                    native_replay_placement_flips=sum(r["placed"]!=r["reference_placed"] for r in orig),
                    native_replay_completion_flips=sum(r["success"]!=r["reference_success"] for r in orig))
    ret=dict(layouts=n, conditions=n*3, rollouts=n*3*4,mean_xy_mm=overview(xy),mean_abs_lateral_mm=overview(lateral),
             placements=placed.sum((0,1)).tolist(), completions=complete.sum((0,1)).tolist(),
             wrong_slot=[sum(bool(row[k]["actual_slot"]) and row[k]["actual_slot"]!=row[k]["task"] for row in rows) for k in range(4)],
             prefix_effect=quantify(prefix),suffix_effect=quantify(suffix),native_effect=quantify(prefix+suffix),
             prefix_effect_if_late_v=quantify(xy[:,:,0]-xy[:,:,2]),prefix_effect_if_late_m=quantify(xy[:,:,1]-xy[:,:,3]),
             suffix_effect_if_early_v=quantify(xy[:,:,0]-xy[:,:,1]),suffix_effect_if_early_m=quantify(xy[:,:,2]-xy[:,:,3]),
             interaction=quantify(xy[:,:,0]-xy[:,:,1]-xy[:,:,2]+xy[:,:,3]),
             layout_larger_absolute_prefix_effect=int((abs(prefix.mean(1))>abs(suffix.mean(1))).sum()),
             case_larger_absolute_prefix_effect=int((abs(prefix)>abs(suffix)).sum()),
             prefix_by_task_mm=dict(zip(TASKS,prefix.mean(0).tolist(),strict=True)),
             suffix_by_task_mm=dict(zip(TASKS,suffix.mean(0).tolist(),strict=True)),
             no_layout_10_prefix_gain_mm=float(prefix[np.array(ids)!=10].mean()),
             no_layout_10_suffix_gain_mm=float(suffix[np.array(ids)!=10].mean()),
             cut={m:entry(m) for m in MODES})
    return ret,layout_rows,individual


def chart(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    rows=[r for r in rows if r["cohort"]=="final"]
    fig,ax=plt.subplots(figsize=(9.6,8.4),layout="constrained")
    ax.axvline(0,color="#444",lw=1)
    y=np.arange(len(rows))
    early=np.array([r["early_moe_gain_mm"] for r in rows])
    late=np.array([r["late_moe_gain_mm"] for r in rows])
    ax.hlines(y,np.minimum(early,late),np.maximum(early,late),color="#c9d0d4",lw=1.5)
    a=ax.scatter(early,y,s=40,color="#00796b",marker="o",zorder=3)
    b=ax.scatter(late,y,s=35,color="#b34517",marker="D",zorder=3)
    ax.set_yticks(y,labels=[r["layout_id"] for r in rows])
    ax.invert_yaxis()
    ax.set_ylabel("최종 평가 배치 ID",fontproperties=font)
    ax.set_xlabel("바닐라를 MoE로 바꿨을 때 감소한 최종 수평 오차 (mm)     ·     양수면 MoE가 유리",fontproperties=font)
    ax.set_title("25개 미학습 배치에서 전반·후반 모델을 각각 바꾼 결과",loc="left",fontproperties=font,fontsize=15)
    ax.legend([a,b],["처음 210스텝","210스텝 이후"],loc="lower right",prop=font)
    ax.grid(axis="x",alpha=.2)
    ax.spines[["right","top"]].set_visible(False)
    fig.savefig(ROOT/"all_25_layouts.png",dpi=155)
    plt.close(fig)


def main():
    data={}
    for p in ROOT.glob("[0-9][0-9]_*.json"):
        for v in json.loads(p.read_text()):
            k=(v["layout_id"],v["task"],v["prefix"],v["suffix"])
            assert k not in data
            data[k]=v
    assert set(data)==set(product(range(30),TASKS,MODES,MODES))
    all_layouts,all_rows,summary=[],[],{}
    for cohort,ids in [("final",list(range(5,30))),("dev",list(range(5)))]:
        summary[cohort],rr,raw=report(ids,data,cohort)
        all_layouts.extend(rr)
        all_rows.extend(raw)
    summary["method"]="CUT=210 control steps at 20 Hz, replan 10, horizon 500. Gains are balanced paired contrasts in final block XY error. Positive favors MoE. Bootstrap resamples entire layouts with replacement."
    save_csv("by_layout.csv",all_layouts)
    save_csv("rollouts.csv",all_rows)
    (ROOT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    chart(all_layouts)


if __name__=="__main__":
    main()
