from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

out=Path(__file__).resolve().parent
s=pd.read_csv(out/'summary.csv').set_index(['source','model'])
models=['575','865','725_ON','755_OFF','755_ON']
labels=['575','865 parent','725 · ON','755 · OFF','755 · ON']
fig,axes=plt.subplots(1,3,figsize=(10,3.6),layout='constrained')
for ax,source,col,title in zip(axes,['later','original','stack'],['error_mm','error_mm','error3d_mm'],
                               ['Task 1 · additional 120','Task 1 · original 150','Task 2 · original 60']):
    values=s.loc[source].loc[models,col]
    bars=ax.barh(labels,values,color=['#455770','#9babb8','#367991','#c4cbd0','#14665e'])
    ax.invert_yaxis()
    ax.set_title(title,fontsize=11)
    ax.set_xlabel('Signed centerward error (mm)' if source!='stack' else '3D prediction error (mm)',fontsize=9)
    ax.axvline(0,color='#444',lw=.7)
    ax.margins(x=.2)
    if source != 'stack':
        ax.set_xlim(0, 27)
    ax.bar_label(bars,fmt='%.2f',padding=2,fontsize=8)
fig.savefig(out/'comparison.png',dpi=180)
