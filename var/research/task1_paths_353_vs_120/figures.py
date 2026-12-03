from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from subprocess import check_output
out=Path(__file__).resolve().parent
font=FontProperties(fname=check_output(['fc-match','-f','%{file}','Noto Sans CJK KR']).decode())
plt.rcParams['font.family']=font.get_name()
d=pd.read_csv(out/'cycles.csv');p=pd.read_csv(out/'matched.csv');curves=np.load(out/'curves.npy')
p['before_down20']=p.endpoint_in-p.late_in
order=['Red','Yellow','Wood','Green','Blue']; labels=['빨강','노랑','나무','초록','파랑']
cols=['start_gap','peak','sec','length','bend','before_down20','late_in','endpoint_in']
score=p.groupby('color')[cols].median().reindex(order);score.insert(0,'n',p.groupby('color').size());score.to_csv(out/'paired_summary.csv');print(score.round(1).to_string())
fig,axs=plt.subplots(2,5,figsize=(15,6),sharex='row',sharey='row')
for j,(c,label) in enumerate(zip(order,labels)):
 group=p[p.color==c]; ax=axs[0,j]
 for field,nm,col in [('old_ep','기존','#416c9f'),('new_ep','추가','#bf532c')]:
  ids=[d.index[(d.ep==i)&(d.color==c)][0] for i in group[field]]
  profile=curves[ids,:,2]-curves[ids,-1:,2]
  x=np.linspace(0,100,profile.shape[1]); q=np.quantile(profile,[.25,.5,.75],axis=0);ax.fill_between(x,q[0],q[2],alpha=.16,color=col);ax.plot(x,q[1],color=col,label=nm)
 ax.set_title(f'{label} ({len(group)}쌍)');ax.set_xlabel('파지 → 열기 (%)');ax.grid(alpha=.2)
 ax2=axs[1,j]
 for k,field in enumerate(['before_down20','endpoint_in']):
  vals=group[field].dropna().to_numpy();offset=np.random.default_rng(77).uniform(-.09,.09,len(vals))
  ax2.scatter(k+offset,vals,s=10,alpha=.35,c='#5e5369')
  ax2.hlines(np.median(vals),k-.17,k+.17,color='#8c2335',lw=3)
 ax2.axhline(0,color='k',lw=.6);ax2.set_xticks([0,1],['마지막 2cm 시작','집게 열기']);ax2.set_xlim(-.43,1.43);ax2.grid(axis='y',alpha=.2)
axs[0,0].set_ylabel('놓는 높이 대비 집게 높이 (mm)');axs[0,0].legend();axs[1,0].set_ylabel('추가 − 기존: 적층 중앙 방향 성분 (mm)')
fig.suptitle('같은 색·유사한 출발점의 실물 Task1 시연 비교\n위: 중앙값과 사분위 범위  /  아래: 짝별 값과 중앙값 (음수면 중앙에서 먼 쪽)')
fig.tight_layout();fig.savefig(out/'paths_by_color.png',dpi=175);plt.close(fig)
