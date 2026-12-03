"""Summarize the matched probes. Rebuild after the 100k checkpoint becomes available."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

out=Path(__file__).resolve().parent
labels={"grasp":"첫 빨강 파지","red":"빨강 하강","yellow":"노랑 하강","green_place":"초록 하강","whole":"시연 전체"}
colors={"grasp":"#385898","red":"#bd4940","yellow":"#946800","green_place":"#11795c","whole":"#626872"}
markers={"grasp":"D","red":"o","yellow":"^","green_place":"s","whole":"x"}
plan={(r["trial"],r["region"]):r for r in json.loads((out/"plan.json").read_text())}
summary=[]
for step in (5000,10000,30000,50000,60000,100000):
    path=out/f"{step:06}"/"combined.csv"
    if not path.is_file():
        continue
    with path.open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(plan)==240
    assert {(int(r["trial"]),r["region"]) for r in rows}==set(plan)
    for r in rows:
        ref=plan[int(r["trial"]),r["region"]]
        assert all(json.loads(r[field])==ref[field] for field in ("scenes","frames"))
    for name in labels:
        selected=[r for r in rows if r["region"]==name]
        cos=np.array([float(r["cosine"]) for r in selected])
        assert len(cos)==48 and np.all(np.isfinite(cos))
        summary.append(dict(step=step,region=name,trials=len(cos),negative=int(sum(cos<0)),
                            conflict_percent=100*float(np.mean(cos<0)),median_cosine=float(np.median(cos)),
                            slot_loss_mean=float(np.mean([float(r["slot_loss"]) for r in selected])),
                            stack_loss_mean=float(np.mean([float(r["stack_loss"]) for r in selected]))))
with (out/"summary.tmp").open("w") as f:
    w=csv.DictWriter(f,fieldnames=summary[0].keys())
    w.writeheader();w.writerows(summary)
(out/"summary.tmp").replace(out/"summary.csv")
font=font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family":font.get_name(),"axes.unicode_minus":False,"font.size":11})
fig,axes=plt.subplots(1,2,figsize=(10.6,5.5))
fig.subplots_adjust(top=.76,bottom=.25,left=.09,right=.98,wspace=.27)
steps=sorted({r["step"] for r in summary})
for ax,key,title in zip(axes,("conflict_percent","median_cosine"),("충돌한 배치 비율 (%)","그래디언트 코사인 유사도 중앙값"),strict=True):
    for name,label in labels.items():
        rs=[r for r in summary if r["region"]==name]
        ax.plot([r["step"]/10000 for r in rs],[r[key] for r in rs],label=label,lw=1.7,ms=6,
                marker=markers[name],color=colors[name],linestyle="--" if name=="whole" else "-")
    ax.set_title(title,fontsize=13,loc="left")
    ax.set_xticks([s/10000 for s in steps],[f"{s/10000:g}" for s in steps])
    ax.set_xlabel("체크포인트 (만 스텝)")
    ax.grid(axis="y",alpha=.22)
    ax.spines[['top','right']].set_visible(False)
axes[0].set_ylim(-3,103)
axes[1].set_ylim(-1,1)
axes[1].axhline(0,color="#666",alpha=.45,lw=.8)
fig.suptitle("파지와 놓기 하강에서 슬롯·적층 그래디언트는 어떻게 달라지는가",x=.075,y=.97,ha="left",fontsize=18)
fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.07),ncol=5,frameon=False)
fig.text(.075,.035,"구간당 고정된 48개 배치. 체크포인트마다 같은 장면·프레임·태스크별 flow noise를 재사용했다.",fontsize=10)
fig.savefig(out/"phase-conflict.tmp.png",dpi=150)
(out/"phase-conflict.tmp.png").replace(out/"phase-conflict.png")
