from pathlib import Path
import json, math
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
rows=[];pairs=[];groups={}
for path in sorted(out.glob('[0-9][0-9][0-9]_*.json')):
 branches=json.load(open(path))
 assert len(branches)==2 and len({r['start_hash'] for r in branches})==1
 ep=branches[0]['ep'];color=branches[0]['color'];hist=branches[0]['history']
 groups[ep,color]=branches
 pairs.append(dict(ep=ep,color=color,history=hist,slot_prompt=branches[0]['xy_outcome'],stack_prompt=branches[1]['xy_outcome']))
 for r in branches:
  curve=np.array(r['trail']);pts=curve[:,1:3];targets=np.array(r['targets']);dist=np.linalg.norm(pts[:,None]-targets,axis=-1)
  own=int(r['prompt']=='stack');opp=1-own;unit=targets[opp]-targets[own];unit/=np.linalg.norm(unit)
  direction=(pts[-1]-targets[own])@unit*1000
  row={k:v for k,v in r.items() if k not in ('trail','targets','start_xyz','image_mae','native_geometry')}
  row.update(prompt_matches_history=r['history']==r['prompt'],ever_near_slot=bool((dist[:,0]<=.020).any()),ever_near_stack=bool((dist[:,1]<=.020).any()),
    min_slot_mm=dist[:,0].min()*1000,min_stack_mm=dist[:,1].min()*1000,
    at_prompt_native_geometry=r['native_geometry'][own],start_image_mae=max(r['image_mae']),
    stable_release=r['xy_outcome']!='timeout',terminal_contact=bool(curve[-1,4]),
    toward_other_endpoint_mm=direction)
  for k,tag in enumerate(["slot","stack"]):
   visits=np.flatnonzero(np.convolve((dist[:,k]<=.020).astype(int),np.ones(10,dtype=int),mode="valid")==10)
   row["first_stay_"+tag]=int(visits[0]) if len(visits) else np.nan
  row["terminal_target_xy"]=("slot","stack")[dist[-1].argmin()] if dist[-1].min()<=.020 else "elsewhere"
  ids=np.flatnonzero(curve[:,3]>=curve[-1,3]+.02)
  row["late_toward_other_mm"]=float((pts[-1]-pts[ids[-1]])@unit*1000) if len(ids) and row["stable_release"] else np.nan
  rows.append(row)
d=pd.DataFrame(rows);p=pd.DataFrame(pairs)
d.to_csv(out/'results.csv',index=False);p.to_csv(out/'pairs.csv',index=False)
print(pd.crosstab([d.color,d.history,d.prompt],d.xy_outcome))
print('red switch',pd.crosstab(p[p.color=='red'].slot_prompt,p[p.color=='red'].stack_prompt))
print('later switch',pd.crosstab(p[p.color!='red'].slot_prompt,p[p.color!='red'].stack_prompt))
for (red,match),g in d.groupby([d.color=='red','prompt_matches_history']):
 print('red',red,'match',match,'n',len(g),'ownxy',sum(g.xy_outcome==g.prompt),'oppxy',sum((g.xy_outcome!=g.prompt)&g.xy_outcome.isin(['slot','stack'])),'outside',sum(g.xy_outcome=='elsewhere'),'timeout',sum(g.xy_outcome=='timeout'),'strict',sum(g.at_prompt_native_geometry))
print('timeout holding',d[d.xy_outcome=='timeout'].terminal_contact.value_counts().to_dict())
print('max errors',d[['start_state_error','start_image_mae','replay_max_diff']].max())
# Paired traces in table coordinates. Each cell has one identical starting scene.
eps=sorted({e for e,c in groups});fig,axs=plt.subplots(len(eps),3,figsize=(10,len(eps)*2.3),squeeze=False)
for i,e in enumerate(eps):
 for j,c in enumerate(['red','wood','green']):
  ax=axs[i,j]; ax.set(xlim=(-.27,.14),ylim=(-.25,.25),aspect='equal');ax.tick_params(labelsize=5)
  ax.set_title(f'{e} / {c}',fontsize=8)
  if (e,c) not in groups:continue
  for r,col in zip(groups[e,c],['#1e74a8','#b74434']):
   pts=np.array(r['trail'])[:,1:3];ax.plot(*pts.T,color=col,alpha=.75,lw=1.4);ax.scatter(*pts[-1],s=12,color=col);ax.scatter(*r['start_xyz'][:2],marker='x',s=20,color='black')
  for point,col in zip(r['targets'],['#1e74a8','#b74434']):ax.add_patch(plt.Circle(point,.020,edgecolor=col,fill=False))
fig.suptitle('Paired block tracks | blue: slot prompt, orange: stack prompt | circles: 20 mm',fontsize=12);fig.tight_layout(rect=[0,0,1,.985]);fig.savefig(out/'paired_tracks.png',dpi=150);plt.close(fig)
