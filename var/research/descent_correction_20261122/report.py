from pathlib import Path
import json
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
def equal_color(df,cols):
    return df.groupby('color')[cols].mean().mean().to_dict()
result={}
for source in ['real','added']:
    df=pd.read_csv(out/f'{source}_release.csv')
    wrong=pd.read_csv(out/f'{source}_prompt.csv')
    df=df.merge(wrong[['ep','color','seed','frame','stack_prompt']],on=['ep','color','seed','frame'],validate='one_to_one')
    assert len(df)==(150 if source=='real' else 120) and (df.h==30).all()
    df['prompt_delta']=df.stack_prompt-df.joint
    result[source]=dict(episodes=int(df.ep.nunique()),contexts=len(df),
                        mean_equal_color_mm=equal_color(df,['single','joint','difference','prompt_delta','single_resid_inward_mm','joint_resid_inward_mm']),
                        raw_counts={lab:{'inward_ge10':int((df[lab]>=10).sum()),'inward_ge20':int((df[lab]>=20).sum()),
                                        'nearer_stack_than_demo_release':int(df[lab+'_closer_stack_than_slot'].sum())} for lab in ['joint','single']},
                        switched_prompt_more_stackward=int((df.prompt_delta>0).sum()))
s=pd.read_csv(out/'swaps.csv')
result['swaps']=dict(pairs=len(s),counts=s.groupby('color').size().to_dict(),pair_means=s[['change_mm','top_mm','wrist_mm','state_mm','tip_gap_mm','joint_rms_deg']].mean().to_dict(),
                     wrist_positive=int((s.wrist_mm>0).sum()))
check=pd.read_csv(out/'input_check.csv')
assert len(check)==120 and check[['top_mae','wrist_mae']].to_numpy().max()==0
for prefix,col in [('height','lower_mm'),('grasp','offset_mm')]:
    d=pd.DataFrame([json.loads(f.read_text()) for f in out.glob(f'{prefix}_*.json')]).sort_values(['ep',col])
    assert len(d)==(15 if prefix=='grasp' else 10) and not d.duplicated(['ep',col]).any()
    if prefix=='grasp':
        refs=d[d[col]==0].set_index('ep').hand_xyz_mm
        d['measured_offset_in_hand_mm']=[np.linalg.norm(np.array(r.hand_xyz_mm)-refs[r.ep]) for r in d.itertuples()]
    d.to_csv(out/f'panda_{prefix}.csv',index=False)
    result[prefix]={str(level):dict(n=len(g),released=int(g.released.fillna(False).sum()),strict_slot=int(g.strict_slot.fillna(False).sum()),within_20mm_slot=int((g.end_slot_mm<=20).sum()),
                                    within_20mm_stack=int((g.end_stack_mm<=20).sum()),
                                    mean_inward_mm=float(g[g.released==True].end_inward_mm.mean()),
                                    median_measured_offset_in_hand_mm=(float(g[g.grasped==True].measured_offset_in_hand_mm.median()) if prefix=='grasp' and (g.grasped==True).any() else None)) for level,g in d.groupby(col)}
(out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
