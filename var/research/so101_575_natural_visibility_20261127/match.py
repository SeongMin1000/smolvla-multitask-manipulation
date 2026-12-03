"""Select natural pairs using images and posture only, with no episode reused."""
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import coo_matrix
from frames import OUT,CACHE


def main():
    d=pd.read_csv(OUT/"scenes.csv").merge(pd.read_csv(OUT/"visibility.csv"),on="index",validate="one_to_one")
    d=d.query("vz_mm_s < -5 and height_mm > 5 and 10 <= block_pct <= 65")
    edges=[]
    for color,g in d.groupby("color"):
        vals=lambda cols:g[cols].to_numpy()
        q=vals([f"q{i}" for i in range(5)]);p=vals(["x","y","z"])
        diff=lambda col:vals(col)[:,None]-vals(col)[None,:]
        rms=np.sqrt(((q[:,None]-q[None,:])**2).mean(axis=2))
        tip=np.linalg.norm(p[:,None]-p[None,:],axis=2)
        jaw=np.abs(diff("q5")); h=np.abs(diff("height_mm")); vz=np.abs(diff("vz_mm_s"))
        blk=diff("block_pct"); tape=-diff("tape_pct")
        ok=(rms<=4)&(tip<=15)&(jaw<=4)&(h<=8)&(vz<=30)&(blk>=4)&(tape>=3)
        for i,j in zip(*np.where(ok),strict=True):
            a,b=g.iloc[i],g.iloc[j]
            cost=(rms[i,j]/4+tip[i,j]/15+jaw[i,j]/4+h[i,j]/8+vz[i,j]/30)/5
            edges.append(dict(color=color,hi=int(a.ep),lo=int(b.ep),tip=tip[i,j],rms=rms[i,j],jaw=jaw[i,j],
                              height_gap=h[i,j],vz_gap=vz[i,j],block_gap_pp=blk[i,j],tape_gap_pp=tape[i,j],cost=cost))
    edges=pd.DataFrame(edges)
    # Maximize the number of disjoint pairs, at most 16 per color, then prefer similar poses.
    n=len(edges); colors=sorted(edges.color.unique())
    rows=[*edges.hi,*edges.lo,*[353+colors.index(c) for c in edges.color]]
    a=coo_matrix((np.ones(3*n),(rows,list(range(n))*3)),shape=(353+len(colors),n)).tocsr()
    result=milp(-1000+edges.cost.to_numpy(),integrality=np.ones(n),bounds=Bounds(0,1),
                constraints=LinearConstraint(a,0,np.r_[np.ones(353),np.full(len(colors),16)]))
    assert result.success
    pairs=edges[result.x>.5].sort_values(["color","hi"]).sample(frac=1,random_state=911).reset_index(drop=True)
    assert len(set(pairs.hi)|set(pairs.lo))==len(pairs)*2
    rng=np.random.default_rng(861); pairs["a_is_hi"]=rng.integers(0,2,len(pairs)).astype(bool)
    pairs["pair"]=np.arange(1,len(pairs)+1)
    pairs.to_csv(OUT/"candidate_pairs.csv",index=False)
    for start in range(0,len(pairs),12):
        sheet=Image.new("RGB",(4*2*154,3*144),"#eee"); pen=ImageDraw.Draw(sheet)
        for i,r in enumerate(pairs.iloc[start:start+12].itertuples()):
            x=(i%4)*308;y=(i//4)*144
            for side,ep in enumerate((r.hi,r.lo) if r.a_is_hi else (r.lo,r.hi)):
                px=x+side*154
                im=Image.open(CACHE/f"{ep:03}_{r.color}.png").resize((150,112))
                sheet.paste(im,(px,y+23));pen.text((px+3,y+3),f"{r.pair} {'AB'[side]}",fill="black")
        sheet.save(OUT/f"blind_{start//12+1:02}.jpg",quality=94)
    print("candidate edges",len(edges),"pairs",len(pairs),pairs.groupby("color").size().to_dict())


if __name__=="__main__":
    main()
