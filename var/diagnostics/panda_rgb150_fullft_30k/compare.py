"""Summarize the actual 30k training log and the first qualifying event of each rollout."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'panda_rgb150_direction_60k'))
from summarize import collect, outcomes, COLORS, TASKS, SEEDS
run=Path('/mnt/sda1/lerobot_experiments/panda_rgb150_full_ft_100k_20261201')
train=pd.read_csv(run/'step_metrics.csv',nrows=30000)
assert train.step.tolist()==list(range(1,30001))
cs=[c for c in train if c.endswith('_conflict')]
bands=train.groupby((train.step-1)//10000)[cs].sum()
bands.to_csv(out/'training_conflicts.csv')
print(bands.to_string())
events=[]; runs=[]
for t in TASKS:
    for s in SEEDS:
        m,e=collect(run/'heldout/030000'/f'{s}-{t}.npz')
        assert (m['task'],m['seed'],m['checkpoint'])==(t,s,30000)
        events.extend(e)
        runs.append(dict(task=t,seed=s,**outcomes(m)))
runs=pd.DataFrame(runs)
runs.to_csv(out/'rollouts.csv',index=False)
print(runs.groupby('task').sum(numeric_only=True).drop(columns='seed').to_string())
e=pd.DataFrame(events)
e.to_csv(out/'events.csv',index=False)
first=e.sort_values('step').drop_duplicates(['task','seed','color','stage']).copy()
rows=[]
for (t,c,stage),f in first.groupby(['task','color','stage']):
    sign=(-1 if ((t=='slot' and c=='green') or (t=='stack' and c=='red')) else 1)
    nominal=f.toward_other_task_mm
    relative=nominal if t=='slot' or c=='red' else sign*f.delta_to_support_y_mm
    if c=='yellow': relative=nominal
    rows.append(dict(task=t,color=c,stage=stage,n=len(f),wrong=int(f.wrong_region.sum()),
                     median_toward_mm=nominal.median(),toward=int((nominal>0).sum()),toward20=int((nominal>=20).sum()),
                     min_mm=nominal.min(),max_mm=nominal.max(),median_toward_support_mm=relative.median(),
                     toward_support=int((relative>0).sum()),lateral_median_mm=f.lateral_error_mm.median()))
stats=pd.DataFrame(rows); stats.to_csv(out/'lateral.csv',index=False)
print(stats[stats.stage.isin(['opening','release','low_descent'])].round(2).to_string(index=False))
print('wrong region events',e[e.wrong_region].groupby(['task','color','stage']).seed.agg(list).to_string())
print(first[(first.stage=='opening') & (first.toward_other_task_mm>=15)][['seed','color','task','y_mm','toward_other_task_mm','delta_to_support_y_mm']].to_string(index=False))
