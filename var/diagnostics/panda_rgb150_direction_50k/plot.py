"""Lateral block position at the first low gripper-opening command, with one point per layout/task/color."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

out=Path(__file__).resolve().parent
dest=out.parents[2]/"var/sites/panda-rgb-rollout-10k/dist/50k"
font=font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family":font.get_name(),"axes.unicode_minus":False,"font.size":11})
release={}
for row in csv.DictReader((out/"events.csv").open()):
    if row['stage']=='opening':
        release.setdefault((row['task'],row['color'],row['seed']),float(row['y_mm']))
sources=sorted(out.glob("[0-9]*.npz"))
assert len(sources)==60
fig,ax=plt.subplots(figsize=(9.6,5.1))
fig.subplots_adjust(left=.31,right=.98,top=.76,bottom=.17)
ax.axvspan(-40,40,color="#edf2f5",zorder=0)
for x in [-40,40]:
    ax.axvline(x,color="#72808a",lw=1,ls="--")
for x in [-80,0,80]:
    ax.axvline(x,color="#b0b7bc",lw=.8)
rng=np.random.default_rng(50)
names=[]
colors={"red":"#b44738","yellow":"#ab7810","green":"#147255"}
ko={"red":"빨강","yellow":"노랑","green":"초록"}
i=0
for task,task_name in (("slot","슬롯"),("stack","적층")):
    for j,(color,hexcolor) in enumerate(colors.items()):
        sample=sorted(v for (t,c,_),v in release.items() if t==task and c==color)
        yy=i+rng.uniform(-.17,.17,len(sample))
        ax.scatter(sample,yy,s=32,c=hexcolor,alpha=.77,edgecolor="white",linewidth=.45,zorder=3)
        nominal=(j-1)*80 if task=="slot" else 0
        ax.scatter([nominal],[i],s=100,marker="|",c="black",linewidth=2,zorder=4)
        names.append(f"{task_name}  ·  {ko[color]}    ({len(sample)}회)")
        i+=1
ax.axhline(2.5,color="#bcc5ca",lw=.6)
ax.set_yticks(range(6),names)
ax.set(ylim=(5.55,-.6),xlim=(-120,120),xticks=[-120,-80,-40,0,40,80,120],xlabel="목표판 중앙 기준 좌우 위치 (mm)")
ax.tick_params(length=0,pad=7)
for side in ("top","left","right"): ax.spines[side].set_visible(False)
fig.text(.065,.935,"손을 열기 시작할 때 블록은 어느 칸에 있었나",fontsize=20,fontweight="bold")
fig.text(.066,.865,"5만 스텝  ·  미학습 30개 배치 좌표 재실행  ·  점 하나는 한 배치·한 색에서 처음으로 손을 여는 순간",color="#3c4850")
fig.text(.066,.035,"검은 눈금은 지시된 목표 중심, 점선은 인접한 칸의 경계다. 목표판까지 운반한 뒤 낮게 내려와 손을 연 경우를 집계했다.",fontsize=10,color="#3c4850")
fig.savefig(dest/"opening-positions.png",dpi=155,facecolor="white")
