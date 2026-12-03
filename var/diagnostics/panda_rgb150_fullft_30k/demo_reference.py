"""Compare model and scripted slot opening at the same held-out layouts."""
import os
os.environ.setdefault("MUJOCO_GL","egl")
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from lerobot.grad_project.simulation import panda_three_block_pair as sim

out=Path(__file__).resolve().parent
def reference(seed):
    random.seed(42+seed)
    np.random.seed(42+seed)
    opening={}
    original=sim.demo
    def record(env,color,*args):
        seen=False
        for phase,act in original(env,color,*args):
            yield phase,act
            if phase=='release_rise' and not seen:
                opening[color]=float(env.sim.data.body_xpos[env.body_ids[color]][1])
                seen=True
    sim.demo=record
    try:
        row=sim.qualify(seed,'slot')
    finally:
        sim.demo=original
    return [dict(seed=seed,color=color,demo_opening_y=1000*opening[color],
                 demo_finalize_y=1000*row['landing']['xyz_m'][i][1],scale=row['placement_scale'])
            for i,color in enumerate(sim.COLORS)]
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        ref=pd.DataFrame([r for group in pool.map(reference,range(126,156)) for r in group])
    data=pd.read_csv(out/'opening_and_final.csv').query("task=='slot' and correct_order").merge(ref,on=['seed','color'],validate='one_to_one')
    direction=data.color.map({'red':1,'green':-1})
    data['extra_toward_opening_mm']=direction*(data.opening_y-data.demo_opening_y)
    data['extra_toward_final_mm']=direction*(data.final_y-data.demo_finalize_y)
    data.to_csv(out/'same_layout_demo.csv',index=False)
    for color in ('red','green'):
        for stage in ('opening','final'):
            v=data.loc[data.color==color,'extra_toward_'+stage+'_mm'].to_numpy()
            print(color,stage,len(v),(v>0).sum(),np.median(v),flush=True)
