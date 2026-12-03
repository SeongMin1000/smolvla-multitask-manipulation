from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

out=Path(__file__).resolve().parent
p=pd.read_csv(out/'phase_trials.csv')
assert len(p)==192 and not p.duplicated(['trial','region']).any()
rows=[]
for region,x in p.groupby('region'):
    for module in ['vision','language','connector','expert','projections','action','vlm','all']:
        g=x[module]
        rows.append(dict(region=region,module=module,trials=len(g),negative=int((g<0).sum()),
                         rate=(g<0).mean(),median=g.median()))
s=pd.DataFrame(rows);s.to_csv(out/'phase_summary.csv',index=False)
regions=['grasp','red','yellow','green_place']
labels=['첫 빨강 파지','빨강 놓기','노랑 놓기','초록 놓기']
plt.rcParams.update({'font.family':'Noto Sans CJK KR','font.size':10,'axes.unicode_minus':False})
fig,(a,b)=plt.subplots(1,2,figsize=(11.4,4.5),layout="constrained")
q=s.query("module=='all'").set_index('region').loc[regions]
bars=a.bar(np.arange(4),q.rate*100,.63,color=['#818a93','#c45543','#c59316','#377c60'])
a.bar_label(bars,labels=[f'{n}/48' for n in q.negative],padding=4)
a.set_xticks(np.arange(4),labels)
a.set_ylim(0,max(50,q.rate.max()*100+10))
a.set(ylabel='음의 그래디언트 내적 (%)',title='같은 시연 배치에서 구간별 그래디언트 충돌')
d=pd.read_csv(out/'same_layout_demo.csv')
for i,c in enumerate(['red','green']):
    z=d[d.color==c].sort_values('extra_toward_opening_mm')
    jitter=np.random.default_rng(1034+i).uniform(-.085,.085,len(z))
    b.scatter(i+jitter,z.extra_toward_opening_mm,color=['#c45543','#377c60'][i],alpha=.7,s=30)
    b.plot([i-.19,i+.19],[z.extra_toward_opening_mm.median()]*2,color='#1b2330',lw=2)
b.axhline(0,ls='--',color='0.55',lw=1,zorder=0)
b.set(xlim=(-.6,1.6),xticks=[0,1],xticklabels=['빨강 · 29개 배치','초록 · 12개 배치'],ylabel='시연 대비 중앙 방향 차이 (mm)',title='정상 파지 순서에서 슬롯을 놓기 시작한 위치')
for ax in (a,b):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.16)
    ax.set_axisbelow(True)
fig.savefig(out/'phase_and_placement.png',dpi=170)
print(s.query("module in ['all','action','vision','projections']").round(3).to_string(index=False))
