from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

out=Path(__file__).resolve().parent
colors=['Red','Yellow','Wood','Green','Blue']
fig,axs=plt.subplots(1,2,figsize=(9.8,4.4),sharey=True,constrained_layout=True)
rows=[]
for ax,src,title in zip(axs,['real','added'],['Original Task 1 demonstrations','Later Task 1 demonstrations']):
    table=pd.read_csv(out/(src+'_release.csv'))
    assert not table.duplicated(['ep','color']).any()
    for m,lab,off,col in [('single','Task 1 only (330)',-.18,'#34618c'),('joint','Joint (575)',.18,'#d26b35')]:
        groups=table.groupby('color')[m]
        avg=groups.mean().loc[colors]
        rng=np.random.default_rng(575)
        errors=[]
        for color in colors:
            a=groups.get_group(color).to_numpy()
            lo,hi=np.quantile(rng.choice(a,(15000,len(a))).mean(axis=1),[.025,.975])
            errors.append([avg[color]-lo,hi-avg[color]])
            rows.append(dict(source=src,color=color,model=m,n=len(a),mean_mm=avg[color],ci_low=lo,ci_high=hi))
        ax.bar(np.arange(5)+off,avg,width=.33,color=col,label=lab,yerr=np.array(errors).T,capsize=2.7,error_kw={'elinewidth':1})
    ax.set_title(title,fontsize=12)
    ax.axhline(0,color='#23313b',lw=.8)
    ax.set_xticks(np.arange(5),colors)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
axs[0].set_ylabel('Predicted gripper-command error toward stack (mm)')
axs[0].legend(frameon=False,fontsize=9,loc='upper left')
fig.suptitle('Same Task 1 instruction, sampled 1 second before demonstrated release',fontsize=13)
fig.savefig(out/'release_by_color.png',dpi=170)
pd.DataFrame(rows).to_csv(out/'release_by_color.csv',index=False)
