"""Fixed-observation check for the first gripper decision, plus paired video."""
import json
import sys
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import torch
from run import OUT, COLORS, base, context, trial

rows=[]
for f in ([] if '--video-only' in sys.argv else sorted(OUT.glob('[0-9]*_*_40.json'))):
    ref=json.loads(f.read_text())
    if not ref['grasp_ok']:
        continue
    ep,color=ref['ep'],ref['color']
    ctx=context(ep,color)
    result,frames,state=trial(ctx,40,capture=True)
    np.testing.assert_allclose(result['handoff']['xyz'],ref['handoff']['xyz'],rtol=0,atol=1e-7)
    lift=next(e['frame'] for e in ctx['record']['events'] if e['event']=='lift' and e['color']==color)
    with h5py.File(Path(base.META['raw_source'])/ctx['entry']['source_file']) as data:
        original=[data['obs/'+c+'_image'][lift] for c in base.CAMERAS]
    normal=ctx['lift_ref']
    norm_ori=state.copy()
    norm_ori[3:6]=normal[3:6]
    torch.manual_seed(base.META['seed']+ep*10+COLORS.index(color))
    noise=base.model.model.sample_noise((1,50,base.model.config.max_action_dim),'cuda')
    conditions=[('actual',frames,state),('change_wrist',[frames[0],original[1]],state),
                ('change_orientation',frames,norm_ori),('change_both',[frames[0],original[1]],norm_ori),
                ('native_all',original,normal)]
    for label,imgs,s in conditions:
        a=base.predict(base.model,base.pre,base.post,imgs,s,ctx['entry']['prompt'],noise.clone())
        g=a[:10,-1].clip(-1,1)
        if label=='actual':
            np.testing.assert_allclose(g,np.array(ref['trace'])[:10,4],atol=1e-4,rtol=1e-4)
        rows.append(dict(ep=ep,color=color,condition=label,opening_frames=int(np.sum(g<0)),
                         first_grip_command=float(g[0]),mean_grip_command=float(g.mean()),
                         obs_orientation=state[3:6].tolist(),native_orientation=normal[3:6].tolist()))
    print(ep,color,[(r['condition'],r['opening_frames']) for r in rows[-5:]],flush=True)
if rows:pd.DataFrame(rows).to_csv(OUT/'first_gripper_decision.csv',index=False)
# Chosen because both angle conditions physically lifted the red block on this layout.
for angle in [0,40]:
    r=trial(context(37,'red'),angle,video=OUT/f'comparison_red37_{angle}.mp4')
    old=json.loads((OUT/f'037_red_{angle}.json').read_text())
    assert r['outcome']==old['outcome'] and r['grasp_ok']==old['grasp_ok']
    delta_mm=np.linalg.norm(np.asarray(r['end']['xyz'])-old['end']['xyz'])*1000
    print('VIDEO',angle,r['outcome'],r['steps'],'end displacement in rerun mm',delta_mm,flush=True)
    (OUT/f'video_repeat_{angle}.json').write_text(json.dumps(dict(outcome=r['outcome'],steps=r['steps'],displacement_mm=delta_mm)))
