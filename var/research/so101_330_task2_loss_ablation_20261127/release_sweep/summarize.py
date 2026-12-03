"""Summaries across fixed scenes, equal weight to each color; resample whole episodes."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
fig, plots = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, sharey="row", constrained_layout=True)
rows = []
for col, (source, n) in enumerate([("original",150),("HIL",117)]):
    df = pd.read_csv(out/(source+".csv"))
    df["errA"] = df.A-df.demo
    df["errB"] = df.B-df.demo
    df["gap"] = df.B-df.A
    df["inward"] = df.gap>0
    df["seconds"] = -df.lead/30
    t = np.sort(df.seconds.unique())
    assert len(df)==26*n and len(t)==26 and np.isfinite(df[["demo","A","B"]]).all().all()
    means = df.groupby(["seconds","color"])[["demo","A","B","errA","errB","gap","inward"]].mean().groupby("seconds").mean()
    samples = []
    def sample(g, rng):
        mat = g.pivot(index="ep",columns="seconds",values="gap").to_numpy()
        counts = rng.multinomial(len(mat),np.ones(len(mat))/len(mat),size=4000)
        return counts @ mat / len(mat)
    if source=="HIL":
        rng = np.random.default_rng(575)
        samples = np.mean([sample(g,rng) for _,g in df.groupby("color")],axis=0)
    else:
        samples = sample(df.groupby(["ep","seconds"],as_index=False).gap.mean(),np.random.default_rng(575))
    # Simultaneous bootstrap band over all 26 points; evaluates variation between episodes only.
    width = np.quantile(np.max(abs(samples-means.gap.to_numpy()),axis=1),.95)
    means["gap_lower"] = means.gap-width
    means["gap_upper"] = means.gap+width
    means["source"]=source
    rows.append(means.reset_index())
    ax = plots[0,col]
    ax.plot(t,means.demo,label="Demonstration",color="#242424",linestyle="--",linewidth=2)
    for arm,color in (("A","#2470a4"),("B","#c85d22")):
        ax.plot(t,means[arm],label=arm,color=color,linewidth=2)
    ax.set_title(f"{source} · {n} placements")
    ax.legend()
    ax = plots[1,col]
    ax.plot(t,means.gap,color="#2a7163",linewidth=2)
    ax.fill_between(t,means.gap_lower.to_numpy(),means.gap_upper.to_numpy(),color="#2a7163",alpha=.18)
    ax.set_xlabel("Time before recorded release (s)")
    for axis in plots[:,col]:
        axis.axhline(0,color="0.35",linewidth=.8)
        axis.grid(axis="y",alpha=.23)
plots[0,0].set_ylabel("Movement (mm, + toward center)")
plots[1,0].set_ylabel("B minus A (mm)")
fig.suptitle("Centerward forecast at a fixed 0.5 s horizon")
fig.savefig(out/"comparison.png",dpi=170)
pd.concat(rows).to_csv(out/"summary.csv",index=False)
