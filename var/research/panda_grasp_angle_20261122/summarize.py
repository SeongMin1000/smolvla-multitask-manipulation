import json
from pathlib import Path
import numpy as np
import pandas as pd

out=Path(__file__).resolve().parent
rows=[]
for path in sorted(out.glob('[0-9]*.json')):
    r=json.loads(path.read_text())
    row={k:r[k] for k in ['ep','color','target_angle','start_hash','grasp_ok','close_angle','handoff_angle','lift_mm','outcome']}
    for phase in ['handoff','apex','descent20','release','end']:
        for k in ['signed_mm','slot_mm','center_mm']:
            row[phase+'_'+k]=r.get(phase,{}).get(k)
    row['slot_success']=r.get('strict_slot',False)
    row['release_seconds']=r['release_step']/20 if 'release_step' in r else None
    row['timeout']=r['outcome'].startswith('timeout')
    row['steps']=r.get('steps')
    row['released']=r['outcome'] in ['placed_slot','released_elsewhere','lost_contact_without_opening']
    row['in_stack_instead_of_slot']=False
    row['drift_from_descent20_mm']=None
    if r['grasp_ok']:
        trace=np.asarray(r['trace'])
        assert trace.shape==(r['steps'],8)
        row['first_10_open']=int((trace[:10,4]<0).sum())
        distance=np.linalg.norm(trace[:,:2]-r['slot'],axis=1)*1000
        center_dist=np.linalg.norm(trace[:,:2]-r['center'],axis=1)*1000
        row['entered_slot_or_stack_20mm']=bool(np.minimum(distance,center_dist).min()<20)
        row['end_xy_displacement_mm']=np.linalg.norm(trace[-1,:2]-np.array(r['handoff']['xyz'])[:2])*1000
        row['max_xy_from_handoff_mm']=np.linalg.norm(trace[:,:2]-np.array(r['handoff']['xyz'])[:2],axis=1).max()*1000
        if row['released']:
            row['in_stack_instead_of_slot']=bool(row['end_center_mm']<=20 and row['end_center_mm']<row['end_slot_mm'])
            if 'descent20' in r:
                row['drift_from_descent20_mm']=row['release_signed_mm']-row['descent20_signed_mm']
    rows.append(row)
d=pd.DataFrame(rows)
assert not d.duplicated(['ep','color','target_angle']).any()
assert d.groupby(['ep','color']).start_hash.nunique().max()==1
d.to_csv(out/'trials.csv',index=False)
summary=[]
for angle,g in d.groupby('target_angle'):
    ok=g[g.grasp_ok]
    summary.append(dict(target_angle=int(angle),n=len(g),held=len(ok),actual_handoff_deg_median=ok.handoff_angle.median(),
        opened_first10=int((ok.first_10_open==10).sum()),max_xy_mm_median=ok.max_xy_from_handoff_mm.median(),
        released=int(g.released.sum()),timeout=int(g.timeout.sum()),reached_20mm=int(ok.entered_slot_or_stack_20mm.sum()),
        correct_slot=int(g.slot_success.sum()),center_instead=int(g.in_stack_instead_of_slot.sum()),
        n_descent20_release=int(g.drift_from_descent20_mm.notna().sum()),
        release_seconds_median=ok.release_seconds.median(),end_slot_distance_mm_median=ok.end_slot_mm.median()))
s=pd.DataFrame(summary)
s.to_csv(out/'summary.csv',index=False)
print(s.round(2).to_string(index=False))
print(d.groupby(['target_angle','outcome']).size().to_string())
