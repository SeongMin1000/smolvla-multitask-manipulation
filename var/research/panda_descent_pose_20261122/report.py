import json
from pathlib import Path
import numpy as np
import pandas as pd

out=Path(__file__).resolve().parent
rows=[]
for file in sorted(out.glob('[0-9]*.json')):
    r=json.loads(file.read_text())
    row={k:r[k] for k in ['ep','color','condition','seed','initial_hash','ready','actual_pitch','native_pitch',
                           'prep_shift_mm','prep_inward_mm','prep_peak_shift_mm','attitude_error','source_mae','restore_mae']}
    slot=np.array(r['slot'])
    center=np.array(r['center'])
    axis=(center-slot)/np.linalg.norm(center-slot)
    hand=np.array(r['handoff'])
    row['handoff_slot_mm']=np.linalg.norm(hand[:2]-slot)*1000
    row['handoff_signed_mm']=(hand[:2]-slot)@axis*1000
    row['handoff_height_mm']=(hand[2]-r['table_rest'])*1000
    if r['ready']:
        tr=np.array(r['trace']); p=tr[:,:3]; held=tr[:,3].astype(bool);sup=tr[:,4].astype(bool)
        open_cmd=tr[:,5]<0
        signed=(p[:,:2]-hand[:2])@axis*1000
        row.update(steps=len(tr),settled=r['settled'],slot_success=bool(r['settled'] and r['strict_slot']),
                   first10_open=int(open_cmd[:10].sum()),timeout=not r['settled'],
                   end_signed_mm=float((p[-1,:2]-slot)@axis*1000),end_drift_mm=signed[-1],
                   end_xy_mm=np.linalg.norm(p[-1,:2]-hand[:2])*1000,
                   end_dx_mm=(p[-1,0]-hand[0])*1000,end_dy_mm=(p[-1,1]-hand[1])*1000,
                   end_slot_mm=np.linalg.norm(p[-1,:2]-slot)*1000,end_center_mm=np.linalg.norm(p[-1,:2]-center)*1000)
        row['wrong_center']=bool(r['settled'] and row['end_center_mm']<=20 and row['end_center_mm']<row['end_slot_mm'])
        if r['settled']:
            detach=int(np.flatnonzero(held)[-1]+1) if held.any() else 0
            assert not held[detach:].any() and sup[-1]
            # Last still-held state; include handoff at t=0.
            xyz=np.vstack([hand,p[:detach]])
            last=xyz[-1]
            row.update(release_s=detach/20,release_height_mm=(last[2]-r['table_rest'])*1000,
                       held_drift_mm=(last[:2]-hand[:2])@axis*1000,
                       peak_inward_held_mm=np.max((xyz[:,:2]-hand[:2])@axis)*1000,
                       landed_after_release_drift_mm=(p[-1,:2]-last[:2])@axis*1000)
            h20=r['table_rest']+.020
            hand_contact=np.r_[True,held[:detach]]
            hit=np.flatnonzero((xyz[:-1,2]>=h20)&(xyz[1:,2]<h20)&hand_contact[:-1]&hand_contact[1:])
            row['held_crossed_20mm']=bool(len(hit))
            if len(hit):
                i=hit[-1]; frac=(h20-xyz[i,2])/(xyz[i+1,2]-xyz[i,2])
                xy=xyz[i,:2]+frac*(xyz[i+1,:2]-xyz[i,:2])
                row['drift_last20_mm']=(last[:2]-xy)@axis*1000
    rows.append(row)
d=pd.DataFrame(rows)
assert len(d)==150 and d.groupby(['ep','color']).size().eq(6).all(), 'Some paired trials are missing'
assert not d.duplicated(['ep','color','condition']).any()
assert d.groupby(['ep','color']).initial_hash.nunique().max()==1
d.to_csv(out/'trials.csv',index=False)
rows=[]
for c,g in d.groupby('condition'):
    ok=g[g.ready]
    done=ok[ok.settled==True]
    rows.append(dict(condition=c,n=len(g),ready=len(ok),placed=len(done),slot=int(done.slot_success.sum()),center=int(done.wrong_center.sum()),
                     timeout=len(ok)-len(done),angle_med=ok.actual_pitch.median(),prep_max_mm=ok.prep_shift_mm.max(),
                     initial_open10=int((ok.first10_open==10).sum()),early_air_release=int((done.release_height_mm>=20).sum()),
                     release_height_med_mm=done.release_height_mm.median(),release_s_med=done.release_s.median(),
                     descent20=int(done.held_crossed_20mm.sum()),held_drift_med=done.held_drift_mm.median(),
                     end_drift_med=done.end_drift_mm.median(),end_drift_min=done.end_drift_mm.min(),end_drift_max=done.end_drift_mm.max(),
                     end_drift_ge10=int((done.end_drift_mm>=10).sum()),end_drift_ge20=int((done.end_drift_mm>=20).sum())))
s=pd.DataFrame(rows)
s.to_csv(out/'summary.csv',index=False)
print(s.round(2).to_string(index=False))
