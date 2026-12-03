import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
with (HERE/"paired_results.csv").open() as stream:
    rows = [r for r in csv.DictReader(stream) if r["release_difference_mm"]]
plt.rcParams.update({"font.family":"Noto Sans CJK JP", "axes.unicode_minus":False})
fig, ax = plt.subplots(figsize=(6.6, 5.8), layout="constrained")
values = np.array([[float(r["single_release_mm"]),float(r["joint_release_mm"])] for r in rows])
lo = np.floor((values.min()-2)/10)*10
hi = np.ceil((values.max()+2)/10)*10
ax.plot([lo,hi],[lo,hi],ls="--",lw=1.1,color="#777777",label="두 모델의 놓기 위치가 같음")
for label, color, marker, name in [("single","#ad4d22","o","단독 모델이 운반"),("joint","#20678a","s","공동 모델이 운반")]:
    data = values[[r["prefix"]==label for r in rows]]
    ax.scatter(data[:,0],data[:,1],s=38,facecolors="none",edgecolors=color,linewidths=1.3,marker=marker,
               label=f"{name} ({len(data)}쌍)")
ax.axhline(0,lw=.8,color="#aaa")
ax.axvline(0,lw=.8,color="#aaa")
ax.set(xlim=(lo,hi), ylim=(lo,hi), aspect="equal",
       xlabel="단독 모델의 첫 방출 좌우 오차 (mm)",ylabel="공동 모델의 첫 방출 좌우 오차 (mm)")
ax.set_title("같은 하강 자세에서 왼쪽 슬롯에 놓은 위치",pad=12)
ax.legend(loc="best",fontsize=8,framealpha=.9)
ax.grid(alpha=.12)
fig.supxlabel("양수는 가운데 칸 방향, 음수는 반대 방향. 두 모델이 모두 놓은 상태만 표시.",fontsize=9)
fig.savefig(HERE/"first_release.png",dpi=160)
