import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors

out=Path(__file__).resolve().parent
with (out/"summary.csv").open() as f:
    rows={(r["model"],r["stage"],r["color"]):int(r["negative"]) for r in csv.DictReader(f) if r["params"]=="all"}
stages=["grasp","lift_transport","transport_hover","place","release_rise","return"]
labels=["Grasp","Lift / early transport","Transport to hover","Placement descent","Release / rise","Return"]
columns=["red","yellow","green","mixed"]
fig, axes=plt.subplots(1,2,figsize=(10.5,4.6),layout="constrained",sharey=True)
norm=colors.Normalize(0,48)
for ax,kind,title in zip(axes,["full","expert"],["Full fine-tuning","Expert-only"],strict=True):
    data=np.array([[rows[kind,s,c] for c in columns] for s in stages])
    im=ax.imshow(data,cmap="Blues",norm=norm,aspect="auto")
    ax.set_xticks(range(4),["Red","Yellow","Green","Mixed"])
    ax.set_yticks(range(6),labels)
    ax.axvline(2.5,color="0.45",linestyle="--",linewidth=1)
    ax.set_title(title,weight="bold")
    ax.tick_params(length=0,pad=5)
    for (i,j),v in np.ndenumerate(data):
        ax.text(j,i,str(v),ha="center",va="center",color="white" if v>=28 else "#102236")
bar=fig.colorbar(im,ax=axes,shrink=.84,ticks=[0,12,24,36,48])
bar.set_label("Conflicts per 48 batches")
fig.suptitle("Slot vs. stack gradient conflicts at 100,000 updates",fontsize=14,weight="bold")
fig.savefig(out/"phase_conflicts.png",dpi=175)
