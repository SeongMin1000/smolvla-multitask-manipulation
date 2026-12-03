import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/home/eslab/lerobot')
sys.path.insert(0,str(ROOT/'project/scripts/tools'))
from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_pcgrad_pilot_retention import bootstrap_delta
from evaluate_smolvla_pcgrad_learning_curve import build_reused_plan

out = ROOT/'var/research/pcgrad_pilot_retention_20261017/release_refresh'
reference = ROOT/'outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1'
_,_,_,parts,_ = build_reused_plan(reference)
plan = json.loads((out/'manifest.json').read_text())['plan']
geometry = json.loads((reference/'direction_evaluation/validation.json').read_text())
fk = URDFFK(geometry['urdf'])
normal = np.array(geometry['table_plane_normal']);plane = np.eye(3)-np.outer(normal,normal)
rows = []
for arm,step in [('BASE',0),('OFF',1000),('GLOBAL',1000),('MODULE',1000)]:
    forecasts = np.load(out/f'{arm}_{step:06d}_actions.npy')
    for pred,p in zip(forecasts,plan,strict=True):
        ref = np.asarray(parts[p['task'],p['source']][p['episode']].iloc[p['frame']+5].action)
        opened = np.flatnonzero(pred[:,5] >= 35)
        first = int(opened[0]) if len(opened) else None
        row = dict(arm=arm,**{k:p[k] for k in ['task','source','pilot_split','segment_id','color','episode','repeat']},
            open_by8=float((pred[:8,5]>=35).any()),open_by20=float((pred[:20,5]>=35).any()),
            open_by50=float(first is not None),first_open_delay_frames=float(first-5) if first is not None else np.nan,
            first_open_delay_seconds=float((first-5)/30) if first is not None else np.nan,
            opening_planar_vs_demo_release_mm=np.nan,opening_height_vs_demo_release_mm=np.nan,
            opening_3d_vs_demo_release_mm=np.nan)
        if first is not None:
            delta = (fk.points(pred[first])-fk.points(ref))*1000
            row.update(opening_planar_vs_demo_release_mm=float(np.linalg.norm(delta@plane)),
                opening_height_vs_demo_release_mm=float(delta@normal),
                opening_3d_vs_demo_release_mm=float(np.linalg.norm(delta)))
        rows.append(row)
frame = pd.DataFrame(rows);frame.to_csv(out/'full50_opening_position_forecasts.csv',index=False)
keys = ['arm','task','source','pilot_split','segment_id','episode','color']
metrics = [k for k in frame if k not in keys+['repeat']]
segments = frame.groupby(keys,as_index=False)[metrics].mean()
segments.to_csv(out/'full50_opening_position_segments.csv',index=False)
colors = segments.groupby(keys[:4]+['color'],as_index=False)[metrics].mean()
colors.to_csv(out/'full50_opening_position_by_color.csv',index=False)
macro = colors.groupby(keys[:4],as_index=False)[metrics].mean()
macro.to_csv(out/'full50_opening_position_summary.csv',index=False)
paired = [];rng = np.random.default_rng(20261017)
for candidate,reference_arm in [('OFF','BASE'),('GLOBAL','OFF'),('MODULE','OFF')]:
    both = segments[segments.arm == candidate].merge(segments[segments.arm == reference_arm],
        on=keys[1:],suffixes=('_new','_ref'),validate='one_to_one')
    for group,part in both.groupby(['task','source','pilot_split']):
        for metric in ['first_open_delay_frames','opening_planar_vs_demo_release_mm','opening_3d_vs_demo_release_mm']:
            # Opening positions are paired only where BOTH forecasted an opening.
            available = part[(part.open_by50_new == 1)&(part.open_by50_ref == 1)]
            delta = available[['episode','color']].copy()
            delta[metric] = available[metric+'_new']-available[metric+'_ref']
            mean,low,high = bootstrap_delta(delta,metric,rng)
            paired.append(dict(candidate=candidate,reference=reference_arm,
                **dict(zip(['task','source','pilot_split'],group,strict=True)),metric=metric,
                delta=mean,ci_low=low,ci_high=high,paired_segments=len(available)))
pd.DataFrame(paired).to_csv(out/'full50_opening_position_paired.csv',index=False)
checks = dict(no_new_inference=True,threshold=35,opening_forecast_horizon=50,
              frame_time_seconds=1/30,gt_opening_offset=5,
              all_models_T2_Clean_predict_an_opening_within50=bool(frame[(frame.task=='T2')&(frame.source=='clean')].open_by50.eq(1).all()),
              opening_position_reference='Demonstration position at its opening command, even if forecast opens at a later time.',
              limitations=['Forecasted actions only; subsequent50 commands are not assumed to be physically executed.',
                  'Earliest threshold crossing is a command landmark, not measured block separation.',
                  'Opening position comparisons elsewhere may involve both-open subsets.'])
(out/'full50_opening_validation.json').write_text(json.dumps(checks,indent=2)+'\n')
(out/'full50_opening_audit_source.py').write_bytes(Path(__file__).read_bytes())
print(macro[(macro.task=='T2')&(macro.pilot_split!='pilot_train')].round(4).to_string(index=False))
