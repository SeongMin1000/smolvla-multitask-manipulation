"""Plot rollout success and online update conflicts on their respective denominators."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import PercentFormatter

p=Path(__file__).resolve().parent
def read(name):
    with (p/name).open() as f:
        return list(csv.DictReader(f))
font=font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family":font.get_name(),"font.size":10,"axes.unicode_minus":False})
roll=read("rollout_summary.csv")
train=read("training_conflicts.csv")
diag=read("matched_phase_conflicts.csv")
fig,axs=plt.subplots(1,3,figsize=(13.5,4.8))
fig.subplots_adjust(left=.057,right=.985,bottom=.25,top=.77,wspace=.32)
for t,label,col in (("slot","슬롯","#08745a"),("stack","적층","#b35c2a"),("all","전체","#455973")):
    rows=[r for r in roll if r["task"]==t]
    axs[0].plot([int(r["step"])/10000 for r in rows],[100*int(r["success"])/int(r["rollouts"]) for r in rows],
                label=label,color=col,marker="o",ls="--" if t=="all" else "-",ms=5)
axs[0].set_title("미학습 배치 롤아웃 완주율",loc="left")
axs[0].set_ylim(-3,103)
axs[0].yaxis.set_major_formatter(PercentFormatter(100))
axs[0].legend(loc="upper left",frameon=False)
axs[1].plot([int(r['last_step'])/10000 for r in train],[float(r['percent']) for r in train],color="#435772",marker='o',ms=4)
axs[1].set_ylim(0,21)
axs[1].yaxis.set_major_formatter(PercentFormatter(100))
axs[1].set_title("실제 학습 충돌률 · 1만 스텝 구간별",loc="left")
for phase,label,col in (("grasp","첫 빨강 파지","#435772"),("green_place","초록 하강","#08745a"),("whole","시연 전체","#88817c")):
    rows=[r for r in diag if r["region"]==phase]
    axs[2].plot([int(r['step'])/10000 for r in rows],[float(r['median_cosine']) for r in rows],label=label,color=col,marker='o',ms=4)
axs[2].set_title("고정 배치 코사인 유사도 · 중앙값",loc="left");axs[2].set_ylim(-.18,1)
axs[2].axhline(0,color="#818181",lw=.7)
axs[2].legend(loc="lower right",frameon=False)
for ax in axs:
    ax.set_xlabel("학습 스텝 (만)");ax.spines[['right','top']].set_visible(False);ax.grid(axis="y",alpha=.2)
fig.suptitle("SmolVLA 공동학습 · 10만 스텝까지의 비교",x=.055,y=.95,ha="left",fontsize=17)
fig.text(.055,.065,"롤아웃은 체크포인트마다 동일한 미학습 30개 배치에서 두 과제를 수행했다. 구간별 진단은 고정된 학습 배치 48개를 사용했다. PCGrad는 꺼져 있었다.",fontsize=10)
fig.savefig(p/"comparison.png",dpi=150,bbox_inches="tight",pad_inches=.2)
