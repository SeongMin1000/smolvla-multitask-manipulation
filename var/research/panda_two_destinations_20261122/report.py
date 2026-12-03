"""Keep all expert attempts and classify model branches conditional on physical feasibility."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
files=sorted((out/'clearance').glob("[0-9][0-9][0-9]_*.json"))
attempts=[]
pairs=[]
for f in files:
    trial=json.loads(f.read_text())
    branches=trial['branches']
    assert len(set(b['start_hash'] for b in branches))==1
    heads={}
    for b in branches:
        row={k:v for k,v in b.items() if k!='trace'}
        trace=pd.DataFrame(b['trace'])
        near=trace.xy_mm<=20
        # A negative command ramps the actuator open; partial contact may persist.
        row['open_commands_at_goal']=int(((trace.open_cmd<0)&near).sum())
        row['frames_at_goal']=int(near.sum())
        row['both_xy_and_z5']=bool((near&(trace.dz_mm.abs()<=5)).any())
        row['terminal_width_change_mm']=trace.width_mm.iloc[-1]-b['initial_width_mm']
        row['signed_final_z_mm']=trace.dz_mm.iloc[-1]
        row['final_official_geometry']=bool(trace.strict.iloc[-1])
        row['held_after_first_stable']=bool(b['stable_frame'] is not None and trace.held.iloc[b['stable_frame']:].any())
        row['release_at_other_goal']=False
        if b['stable']:
            p=trace.iloc[b['stable_frame']-1]
            xy=np.array([p.x,p.y])
            # Exact goals from the scene, relative to its common centre.
            cfg=Path('/mnt/sda1/lerobot_experiments/panda_adaptive500_expertonly_150k_20261120/train/rollout_150000/config_050.json')
            env=json.loads(cfg.read_text())
            center=np.array(env['target_center'])
            slot=center+np.array(env['slot_offsets'][env['order'].index(b['color'])])
            own,other=(slot,center) if b['goal']=='slot' else (center,slot)
            do,dx=np.linalg.norm(own-xy),np.linalg.norm(other-xy)
            row['release_at_other_goal']=bool(dx<do and dx<=.02)
        row['eligible']=trial['eligible']
        attempts.append(row)
        if b['kind']=='policy' and trial['eligible']:
            heads[b['goal']]=b['correct']
    first=branches[0]
    assert trial['eligible']==(len(heads)==2)
    pairs.append(dict(ep=first['ep'],color=first['color'],eligible=trial['eligible'],
                      slot_ok=heads.get('slot'),stack_ok=heads.get('stack')))
a=pd.DataFrame(attempts); p=pd.DataFrame(pairs)
a.to_csv(out/'trials.csv',index=False);p.to_csv(out/'paired.csv',index=False)
print('preflight',p.groupby('color').eligible.agg(['size','sum']).to_dict())
q=a.query("kind=='policy'")
if len(q):
    metrics=['near','negative_at_goal','opened_at_goal','both_xy_and_z5','stable','correct','release_at_other_goal','final_held','held_after_first_stable','final_official_geometry']
    s=q.groupby(['color','goal'])[metrics].sum()
    s.insert(0,'n',q.groupby(['color','goal']).size())
    s.to_csv(out/'summary.csv');print(s.to_string())
    print('paired outcomes',p[p.eligible].groupby(['slot_ok','stack_ok']).size())
    failures=q[~q.correct]
    print(failures[['ep','color','goal','stable','final_held','signed_final_z_mm','final_xy_mm','open_commands_at_goal','terminal_width_change_mm','last_pile_ok']].round(1).to_string(index=False))
if len(files)==20:
    assert p.ep.nunique()==10 and p.groupby('ep').color.nunique().eq(2).all()
