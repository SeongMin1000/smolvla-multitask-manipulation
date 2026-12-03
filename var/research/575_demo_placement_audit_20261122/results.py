from visual import detect,C,OUT
import numpy as np,pandas as pd,cv2,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
from pathlib import Path
v=pd.read_csv(OUT/'top_blocks.csv')
geom=json.load(open('project/config/target_verifier.json'))
H=cv2.getPerspectiveTransform(np.float32(geom['target_polygon']),np.float32([[0,0],[1,0],[1,1],[0,1]]))
def classify(u,v):
 if not np.isfinite([u,v]).all():return 'undetected'
 x,y=cv2.perspectiveTransform(np.float32([[[u,v]]]),H)[0,0]
 if y<.5:return 'Blue' if x<.5 else 'Green'
 return 'Wood' if x<1/3 else 'Yellow' if x<2/3 else 'Red'
v['slot_region']=[classify(r.u,r.v) for r in v.itertuples()]
f=[]
for ep in range(575):
 im=cv2.imread(f'/tmp/audit575_frames/{ep:03}_final.jpg')
 for i,color in enumerate(C if ep<353 else ['Blue']):
  u,y,*_=detect(im,C.index(color))
  f.append(dict(episode=ep,color=color,u=u,v=y,slot_region=classify(u,y)))
f=pd.DataFrame(f);f.to_csv(OUT/'final_top_blocks.csv',index=False)
for label,data in [('post-release',v.query('task==1')),('ep-end',f.query('episode<353'))]:
 print(label,pd.crosstab(data.color,data.slot_region))
 print('exceptions',data.loc[data.color!=data.slot_region,['episode','color','u','v','slot_region']].to_dict('records'))
t2=v[v.task==2].copy()
r=t2[t2.color=='Red'].set_index('episode').u
t2['du']=t2.u-t2.episode.map(r);print('tower u relative to its base by color',t2.groupby('color').du.agg(['min','max','median']))
print('largest halfwidth ratios', (t2.du.abs()/t2.width).max())
d=pd.read_csv(OUT/'all_cycles.csv')
def stats(g):
 a=g.down20_net_toward_other_mm.dropna()
 return pd.Series(dict(cycles=len(g),matched=len(a),toward_median=a.median(),toward_10mm=(a>=10).sum(),toward_20mm=(a>=20).sum(),toward_max=a.max(),last_halfsecond_median=g.last15_net_toward_other_mm.median(),hover_end_signed_median=g.hover_net_toward_other_mm.median() if g.hover.notna().any() else np.nan,hover_end_planar_median=g.hover_net_planar_mm.median() if g.hover.notna().any() else np.nan))
summary=d.groupby(['task','color']).apply(stats,include_groups=False);summary.to_csv(OUT/'by_task_color.csv')
print(summary.round(1).to_string())
colors=dict(zip(C,['#cc3831','#d69e00','#ac8256','#128357','#3066b8']))
fig,axs=plt.subplots(1,2,figsize=(12,5),sharey=True)
for t,ax in enumerate(axs,1):
 for c in C:
  g=v[(v.task==t)&(v.color==c)]
  ax.scatter(g.u,g.v,s=7,color=colors[c],alpha=.35,label=c)
 q=np.array(geom['target_polygon']+[geom['target_polygon'][0]]);ax.plot(*q.T,c='k',lw=1.5)
 ax.set(xlim=(204,436),ylim=(319,180),aspect='equal',xlabel='Top image x (pixels)',title=['Task 1 - individual slots','Task 2 - successive tower levels'][t-1])
axs[0].set_ylabel('Top image y (pixels)');axs[1].legend(fontsize=8)
fig.suptitle('Real block centers after the arm retreats (one point per detection)');fig.tight_layout();fig.savefig(OUT/'placement_map.png',dpi=170);plt.close(fig)
p=pd.read_csv(OUT/'trajectories.csv.gz')
fig,axs=plt.subplots(2,5,figsize=(15,6),sharex=True,sharey=True)
for t in [1,2]:
 for j,c in enumerate(C):
  ax=axs[t-1,j];g=d[(d.task==t)&(d.color==c)].set_index('episode')
  allxy=[]
  for ep,seg in p[(p.color==c)&p.episode.isin(g.index)].groupby('episode',sort=False):
   xy=seg[['x_mm','y_mm']].to_numpy()
   ax.plot(*xy.T,color=colors[c],alpha=.043,lw=.55,rasterized=True)
   idx=np.linspace(0,len(xy)-1,101).round().astype(int)
   allxy.append(xy[idx])
  med=np.median(allxy,axis=0);ax.plot(*med.T,color='black',lw=1.1);ax.scatter(*med[-1],s=22,c='black')
  ax.set_aspect('equal');ax.set_title(f'Task {t} - {c}');ax.grid(alpha=.2)
  if t==2:ax.set_xlabel('Table axis 1 (mm)')
  if j==0:ax.set_ylabel('Table axis 2 (mm)')
fig.suptitle('Real follower joint trajectories, grasp to opening | black: median at normalized times')
fig.tight_layout();fig.savefig(OUT/'transport.png',dpi=160);plt.close(fig)
