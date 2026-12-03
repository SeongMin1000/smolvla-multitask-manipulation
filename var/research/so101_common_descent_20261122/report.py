"""Report paired command differences and episode-clustered uncertainty."""
from pathlib import Path
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
d = pd.read_csv(out/"paired.csv")
assert len(d)==1764 and not d.duplicated(["episode","color"]).any()
d["difference"]=d.joint-d.single
d["whole_difference"]=d.joint_all-d.single_all
rows = []
for name,mask in [
    ("all", np.ones(len(d),dtype=bool)), ("typical",d.typical), ("less_typical",~d.typical),
    ("densest_quarter",d.neighbor10_deg<=d.groupby("color").neighbor10_deg.transform(lambda v:v.quantile(.25))),
    ("typical_release_in_chunk",d.typical & ((d.release-d.frame)<=50)),
]:
    subset=d.loc[mask]
    for color,g in [("all",subset),*subset.groupby("color")]:
        sums=g.groupby("episode").difference.agg(["sum","count"]).to_numpy()
        rng=np.random.default_rng(575330)
        sample=rng.integers(len(sums),size=(10000,len(sums)))
        means=sums[:,0][sample].sum(1)/sums[:,1][sample].sum(1)
        lo,hi=np.quantile(means,[.025,.975])
        rows.append(dict(group=name,color=color,scenes=len(g),episodes=len(sums),
                         single_mm=g.single.mean(),joint_mm=g.joint.mean(),joint_minus_single_mm=g.difference.mean(),
                         ci_lo=lo,ci_hi=hi,whole_difference_mm=g.whole_difference.mean(),
                         joint_further_inward=int((g.difference>0).sum()),
                         joint_10=int((g.joint>=10).sum()),single_10=int((g.single>=10).sum()),
                         joint_20=int((g.joint>=20).sum()),single_20=int((g.single>=20).sum()),
                         joint_nearer=int(g.joint_nearer_center.sum()),single_nearer=int(g.single_nearer_center.sum())))
summary=pd.DataFrame(rows)
summary.to_csv(out/"summary.csv",index=False)
print(summary[(summary.color=='all') | (summary.group=='typical')].round(2).to_string(index=False))
older=pd.read_csv(out.parent/"descent_correction_20261122/real_transport.csv").query("stage=='down20'").rename(columns={"ep":"episode"})
paired=d.merge(older,on=["episode","color","frame","seed"],validate="one_to_one",suffixes=("","_old"))
assert len(paired)==150
for model in ["joint","single"]:
    delta=paired[model+"_h30"]-paired[model+"_old"]
    print("prior150 same scenes and capped30", model, "MAE/median/max abs difference in mm",float(delta.abs().mean()),float(delta.abs().median()),float(delta.abs().max()))
print("missing or longer than 50",len(d[d.release-d.frame>50]))
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
colors=["all","Red","Yellow","Wood","Green","Blue"]
labels=["다섯 색 전체","빨강","노랑","나무","초록","파랑"]
color_map=["#1c2d40","#bb3533","#ad7a08","#8b6442","#19795a","#365b9a"]
values=summary.query("group == 'typical'").set_index("color").loc[colors].reset_index()
fig,ax=plt.subplots(figsize=(7.9,4.1),layout="constrained")
for i,(row,c) in enumerate(zip(values.itertuples(),color_map,strict=True)):
    ax.plot([row.ci_lo,row.ci_hi],[i,i],color=c,lw=2.4)
    ax.scatter(row.joint_minus_single_mm,i,c=c,s=40,zorder=2)
ax.axvline(0,color="#4d4d4d",lw=1)
ax.set_yticks(range(len(labels)),labels,fontproperties=font);ax.invert_yaxis()
ax.set_xlabel("중앙 방향 오차 차이 (575 공동 − 330 단독, mm)",fontproperties=font)
ax.set_title("자주 등장한 하강 자세  ·  점은 평균, 선은 에피소드 부트스트랩 95% 구간",fontproperties=font,fontsize=14)
ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(axis="y",length=0);ax.grid(axis="x",alpha=.14)
fig.savefig(out/"common_positions.png",dpi=170)
