from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from subprocess import check_output
out=Path(__file__).resolve().parent
plt.rcParams['font.family']=FontProperties(fname=check_output(['fc-match','-f','%{file}','Noto Sans CJK KR']).decode()).get_name()
d=pd.read_csv(out/'cycles.csv');q=np.load(out/'curves.npy')
names=['Red','Yellow','Wood','Green','Blue'];ko=['빨강','노랑','나무','초록','파랑']
fig,axes=plt.subplots(1,5,figsize=(14.5,3.8),sharex=True,sharey=True)
for c,k,ax in zip(names,ko,axes):
 for s,label,col in [('old','기존 222개','#406d9d'),('added','추가 120개','#b54828')]:
  ids=d.index[(d.color==c)&(d.source==s)];xs=q[ids,:,0];v=np.quantile(xs,[.25,.5,.75],axis=0);time=np.linspace(0,100,81)
  ax.fill_between(time,v[0],v[2],color=col,alpha=.14);ax.plot(time,v[1],label=label,color=col,lw=2)
 ax.axhline(0,color='gray',lw=.8);ax.set(xlabel='상공 도착 → 집게 열기 (%)',title=k);ax.grid(alpha=.18)
axes[0].set_ylabel('기존 적층 위치 기준 슬롯 쪽 성분 (mm)');axes[0].legend(fontsize=9)
fig.suptitle('Task2에서 집게가 같은 색 Task1 슬롯 쪽으로 얼마나 움직였나?\n중앙값과 사분위 범위 · 색마다 슬롯 방향이 다름');fig.tight_layout();fig.savefig(out/'descent_by_color.png',dpi=155)
