"""Summarize the preregistered prompt swap; no additional model selection."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path('/home/eslab/lerobot')
out=ROOT/'var/research/task_prompt_conditioning_20261019'
assert (out/'COMPLETE').exists()
episode=pd.read_csv(out/'episode_scores.csv')
colors=pd.read_csv(out/'summary_by_color.csv')
primary=episode[episode.observed_task=='Task2']
metrics=['prompt_shift_toward_slot_mm','prompt_response_rms_mm','task2_positive_slot_mm',
    'task2_planar_rmse_mm','task2_slot_ge10_3frames']
rng=np.random.default_rng(20261019)
def bootstrap(group,column):
    if group.source.iloc[0]=='clean':
        matrix=group.pivot(index='episode',columns='color',values=column).to_numpy()
        return np.mean(matrix[rng.integers(len(matrix),size=(20000,len(matrix)))],axis=(1,2))
    return np.mean([rng.choice(v[column].to_numpy(),(20000,len(v)),replace=True).mean(1)
        for _,v in group.groupby('color')],axis=0)
response=[]
for keys,group in primary.groupby(['precision','model','source','protocol']):
    precision,model,source,protocol=keys
    for metric in metrics:
        boot=bootstrap(group,metric)
        response.append(dict(precision=precision,model=model,source=source,protocol=protocol,
            metric=metric,mean=group.groupby('color')[metric].mean().mean(),
            ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),episodes=group.episode.nunique()))
pd.DataFrame(response).to_csv(out/'response_uncertainty.csv',index=False)
on=primary[primary.model=='ON10K'];off=primary[primary.model=='OFF10K']
paired=on.merge(off,on=['precision','source','observed_task','protocol','episode','color'],suffixes=('_on','_off'),validate='one_to_one')
comparisons=[]
for keys,group in paired.groupby(['precision','source','protocol']):
    precision,source,protocol=keys
    for metric in metrics:
        group=group.copy();group['delta']=group[metric+'_on']-group[metric+'_off']
        boot=bootstrap(group,'delta')
        comparisons.append(dict(precision=precision,source=source,protocol=protocol,metric=metric,
            off=group.groupby('color')[metric+'_off'].mean().mean(),on=group.groupby('color')[metric+'_on'].mean().mean(),
            delta_on_minus_off=group.groupby('color').delta.mean().mean(),
            ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),episodes=group.episode.nunique()))
pd.DataFrame(comparisons).to_csv(out/'paired_on_off.csv',index=False)
# Identify whether precision changes any qualitative conclusion; never select
# the more favorable numerical mode after looking at outcomes.
macro=colors[colors.observed_task=='Task2'].groupby(['precision','model','source','protocol'],as_index=False)[metrics].mean()
macro.to_csv(out/'task2_macro.csv',index=False)
native=macro[macro.precision=='native'];common=macro[macro.precision=='fp32_bf16']
sensitivity=native.merge(common,on=['model','source','protocol'],suffixes=('_native','_common'),validate='one_to_one')
for metric in metrics:sensitivity[metric+'_native_minus_common']=sensitivity[metric+'_native']-sensitivity[metric+'_common']
sensitivity.to_csv(out/'precision_sensitivity.csv',index=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
names=['BASE575','BASE865','BASE822','OFF10K','ON10K']
color_order=['Red','Yellow','Wood','Green','Blue']
sources=['Original865_Task2','clean','Task2_later_branch']
for precision in ['fp32_bf16','native']:
    fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
    for column,source in enumerate(sources):
        frame=colors[(colors.precision==precision)&(colors.source==source)&(colors.observed_task=='Task2')&(colors.protocol=='full_descent_refresh')]
        for row,(metric,title) in enumerate([('task2_positive_slot_mm','Task2 slotward error'),('prompt_shift_toward_slot_mm','Task1 minus Task2 prompt: slotward shift')]):
            matrix=frame.pivot(index='model',columns='color',values=metric).loc[names,color_order]
            ax=axes[row,column]
            limit=max(abs(matrix.to_numpy()).max(),.01)
            im=ax.imshow(matrix,cmap='coolwarm' if row else 'YlOrRd',vmin=-limit if row else 0,vmax=limit)
            ax.set_xticks(range(5),color_order,fontsize=9);ax.set_yticks(range(5),names,fontsize=9)
            ax.set_title(source+'\n'+title,fontsize=10)
            for y in range(5):
                for x in range(5):ax.text(x,y,f'{matrix.iloc[y,x]:.2f}',ha='center',va='center',fontsize=8,
                    color='white' if abs(matrix.iloc[y,x])>.7*limit else 'black')
            fig.colorbar(im,ax=ax,label='mm',shrink=.8)
    fig.suptitle('Recorded Task2 descent; prompt response is separate from target accuracy ('+precision+')')
    fig.savefig(out/f'prompt_comparison_{precision}.png',dpi=170)
    fig.savefig(out/f'prompt_comparison_{precision}.pdf');plt.close(fig)
(out/'summary_source.py').write_bytes(Path(__file__).read_bytes())
print(macro[macro.protocol=='full_descent_refresh'].round(5).to_string(index=False))
