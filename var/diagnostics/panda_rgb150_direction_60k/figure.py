"""Draw matched rollout counts and the empirical lateral placement distributions."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

here=Path(__file__).resolve().parent
font=font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family":font.get_name(),"axes.unicode_minus":False,"font.size":10})
fig,axes=plt.subplots(1,2,figsize=(11.4,5.8),gridspec_kw={"width_ratios":[1,1.5]})
fig.subplots_adjust(left=.135,right=.97,top=.78,bottom=.22,wspace=.37)
colors={50000:"#888f93",60000:"#04735f"}
with (here/"rollout_comparison.csv").open() as f:
    counts={(r['task'],r['metric']):r for r in csv.DictReader(f)}
items=[(t,m) for t in ('slot','stack') for m in ('lift_red','all_lifted','success')]
names=['슬롯 · 첫 빨강 파지','세 블록 파지','완주','적층 · 첫 빨강 파지','세 블록 파지','완주']
ax=axes[0]
for i,step in enumerate(colors):
    vals=[int(counts[k][f'at_{step//1000}k']) for k in items]
    y=np.arange(len(items))+(i-.5)*.33
    ax.barh(y,vals,height=.3,color=colors[step],label=f'{step//10000}만')
    for x,h in zip(vals,y,strict=True): ax.text(x+.25,h,str(x),va='center',fontsize=9)
ax.set_yticks(range(6),names);ax.invert_yaxis();ax.set_xlim(0,33)
ax.set_xlabel("미학습 30개 배치 중 성공 횟수")
ax.set_title("롤아웃 결과",loc='left')
ax.axhline(2.5,color="#c6ccca",lw=.7)
ax.legend(ncol=2,frameon=False,loc="lower right",bbox_to_anchor=(1.02,1.02))
ax=axes[1]
ax.axvspan(-40,40,color="#edf2f3")
for x in (-40,40):ax.axvline(x,color='#7f898e',ls='--',lw=.8)
for x in (-80,0,80):ax.axvline(x,color='#bfc7c8',lw=.7)
items=[(t,c) for t in ('slot','stack') for c in ('red','yellow','green')]
max_x=120.
for i,(step,d) in enumerate(((50000,here.parent/'panda_rgb150_direction_50k'),(60000,here))):
    with (d/'events.csv').open() as f: rows=list(csv.DictReader(f))
    rng=np.random.default_rng(60)
    for j,(t,c) in enumerate(items):
        unique={}
        for r in rows:
            if (r['stage'],r['task'],r['color'])==('opening',t,c): unique.setdefault(int(r['seed']),float(r['y_mm']))
        vals=np.asarray(list(unique.values()))
        if not len(vals):continue
        h=j+(i-.5)*.34
        ax.scatter(vals,h+rng.uniform(-.055,.055,len(vals)),s=18,c=colors[step],alpha=.64,linewidth=0)
        ax.scatter(np.median(vals),h,s=80,marker='|',color=colors[step],linewidths=2)
        max_x=max(max_x,np.max(np.abs(vals))+7)
ax.set(xlim=(-max_x,max_x),ylim=(5.55,-.55),xticks=[-80,-40,0,40,80],xlabel='목표판 중앙 기준 블록 좌우 위치 (mm)')
ax.set_yticks(range(6),['슬롯 · 빨강','노랑','초록','적층 · 빨강','노랑','초록'])
ax.axhline(2.5,color="#b7c2be",lw=.7)
ax.set_title("그리퍼를 열기 시작한 순간의 블록 위치",loc='left')
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
fig.suptitle("5만·6만 스텝에서의 파지와 놓기",x=.06,y=.95,ha='left',fontsize=18)
fig.text(.06,.065,"점은 배치·색별 첫 저고도 놓기이고, 세로 표식은 중앙값이다. 슬롯 중심은 −80 / 0 / +80 mm, 적층 중심은 0 mm이다.",fontsize=10)
fig.savefig(here/'rollout-placement.png',dpi=150)
