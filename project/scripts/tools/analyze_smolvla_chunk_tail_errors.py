#!/usr/bin/env python3
"""Episode-level tail errors and predicted opening positions on fixed chunks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_transport_direction import table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation',type=Path,required=True)
    parser.add_argument('--comparison',type=Path,required=True)
    parser.add_argument('--urdf',type=Path,required=True)
    args=parser.parse_args()
    out=args.comparison/'tail_errors';out.mkdir(exist_ok=False)
    manifest=json.loads((args.evaluation/'manifest.json').read_text())
    prior=pd.read_csv(args.comparison/'segment_scores.csv',dtype={'model':str})
    contexts={(p['segment_id'],p['frame'],p['seed']):(i,p) for i,p in enumerate(manifest['plan'])}
    root=Path('/home/eslab/.cache/huggingface/lerobot/eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged')
    raw=table(root);actions={int(ep):np.stack(g.sort_values('frame_index').action) for ep,g in raw.groupby('episode_index')}
    fk=URDFFK(args.urdf);fk.validate()
    fk_meta=json.loads((args.comparison.parent/'validation.json').read_text())
    normal=np.array(fk_meta['table_plane_normal']);plane=np.eye(3)-np.outer(normal,normal)
    rows=[]
    for label,group in prior.groupby('model',sort=False):
        predictions=np.load(args.evaluation/f'{label}_actions.npy',mmap_mode='r')
        for record in group.to_dict('records'):
            i,p=contexts[(record['segment_id'],record['anchor_frame'],record['seed'])]
            release_offset=int(record['anchor_lead_frames']);command=predictions[i,:p['horizon']]
            ref=actions[record['episode']][p['frame']:p['frame']+p['horizon']]
            actual=fk.points(command);truth=fk.points(ref);error=(actual-truth)*1000
            planar=np.linalg.norm(error@plane,axis=1);three_d=np.linalg.norm(error,axis=1)
            near=planar[release_offset-14:release_offset+1];whole=planar[:release_offset+1]
            assert np.isclose(np.sqrt((near**2).mean()),record['planar_rmse_mm'])
            row=dict(model=label,color=record['color'],episode=record['episode'],
                near_release_planar_rmse_mm=record['planar_rmse_mm'],
                near_release_planar_peak_mm=float(near.max()),chunk_planar_peak_mm=float(whole.max()),
                near_release_3d_peak_mm=float(three_d[release_offset-14:release_offset+1].max()),
                chunk_3d_peak_mm=float(three_d[:release_offset+1].max()),
                near_release_over10=bool((near>=10).any()),near_release_over20=bool((near>=20).any()),
                chunk_over10=bool((whole>=10).any()),chunk_over20=bool((whole>=20).any()),
                near_release_frames_over10_fraction=float((near>=10).mean()),
                near_release_frames_over20_fraction=float((near>=20).mean()))
            opens=np.flatnonzero(command[:,5]>=35)
            sustained=next((t for t in range(len(command)-2) if (command[t:t+3,5]>=35).all()),None)
            row['contains_open_command']=bool(len(opens));row['contains_sustained_open_command']=sustained is not None
            row['open_first_delay_frames']=int(opens[0])-release_offset if len(opens) else np.nan
            if len(opens):
                first=int(opens[0]);difference=(actual[first]-truth[release_offset])*1000
                row.update(open_planar_vs_demo_release_mm=float(np.linalg.norm(difference@plane)),
                    open_height_vs_demo_release_mm=float(difference@normal),open_3d_vs_demo_release_mm=float(np.linalg.norm(difference)),
                    open_planar_vs_same_time_mm=float(planar[first]))
                assert np.isclose(row['open_planar_vs_demo_release_mm'],record['open_command_planar_vs_demo_release_mm'])
            rows.append(row)
    scores=pd.DataFrame(rows);scores.to_csv(out/'episode_scores.csv',index=False)
    summaries=[]
    for key,group in list(scores.groupby(['model','color']))+[((label,'ALL_POOLED'),group) for label,group in scores.groupby('model')]:
        model,color=key;n=len(group)
        row=dict(model=model,color=color,episodes=n,open_count=int(group.contains_open_command.sum()),
            sustained_open_count=int(group.contains_sustained_open_command.sum()),no_open_count=int((~group.contains_open_command).sum()))
        for metric in ['near_release_over10','near_release_over20','chunk_over10','chunk_over20']:
            row[metric+'_count']=int(group[metric].sum());row[metric+'_fraction']=float(group[metric].mean())
        for metric in ['near_release_planar_rmse_mm','near_release_planar_peak_mm','chunk_planar_peak_mm','near_release_3d_peak_mm','chunk_3d_peak_mm']:
            row[metric+'_mean']=float(group[metric].mean());row[metric+'_p95']=float(group[metric].quantile(.95));row[metric+'_max']=float(group[metric].max())
        for metric in ['open_planar_vs_demo_release_mm','open_height_vs_demo_release_mm','open_3d_vs_demo_release_mm','open_planar_vs_same_time_mm','open_first_delay_frames']:
            row[metric+'_mean']=float(group[metric].mean());row[metric+'_p95']=float(group[metric].quantile(.95))
        for threshold in [10,20]:
            opened=group[group.contains_open_command]
            row[f'open_planar_over{threshold}_count']=int((opened.open_planar_vs_demo_release_mm>=threshold).sum())
            row[f'open_height_abs_over{threshold}_count']=int((opened.open_height_vs_demo_release_mm.abs()>=threshold).sum())
        summaries.append(row)
    summary=pd.DataFrame(summaries);summary.to_csv(out/'summary.csv',index=False)
    rng=np.random.default_rng(20261015);pairs=[]
    for left,right in [('822','865'),('initial_PCGrad','822'),('initial_PCGrad','865'),('755_ON','755_OFF'),('initial_PCGrad','initial_PCGrad_OFF'),('FP32_ON','FP32_OFF'),('FP32_OFF','822'),('FP32_ON','822')]:
        if left not in set(scores.model) or right not in set(scores.model):continue
        merged=scores[scores.model==left].merge(scores[scores.model==right],on=['episode','color'],suffixes=('_left','_right'),validate='one_to_one')
        for color,group in list(merged.groupby('color'))+[('ALL_POOLED',merged)]:
            for metric in ['near_release_planar_peak_mm','chunk_planar_peak_mm','near_release_over10','near_release_over20','chunk_over10','chunk_over20']:
                delta=group[metric+'_left'].astype(float).to_numpy()-group[metric+'_right'].astype(float).to_numpy()
                boot=rng.choice(delta,(5000,len(delta)),replace=True).mean(1)
                pairs.append(dict(left=left,right=right,color=color,metric=metric,episodes=len(delta),delta=float(delta.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
            both=group[group.contains_open_command_left&group.contains_open_command_right]
            for metric in ['open_planar_vs_demo_release_mm','open_3d_vs_demo_release_mm']:
                if not len(both):continue
                delta=(both[metric+'_left']-both[metric+'_right']).to_numpy();boot=rng.choice(delta,(5000,len(delta)),replace=True).mean(1)
                pairs.append(dict(left=left,right=right,color=color,metric=metric+'_both_open_only',episodes=len(delta),delta=float(delta.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
    pd.DataFrame(pairs).to_csv(out/'paired_comparisons.csv',index=False)
    worst=scores.sort_values('chunk_planar_peak_mm',ascending=False).groupby(['model','color']).head(3)
    worst.to_csv(out/'largest_error_episodes.csv',index=False)
    checks=dict(protocol='Same release-reaching single chunk. Primary near-release window=last15 frames through demo opening; secondary whole window=anchor through demo opening.',
        thresholds_mm=[10,20],threshold_rule='At least one frame with modeled planar command error >= threshold; not a robot failure code.',
        opening='First predicted >=35 gripper command; sustained three-frame opening reported separately.',
        open_position_reference='Demonstration release position; signed height relative to calibrated table normal. Also report same-time reference error.',
        block_size_mm=[40,40,20],block_geometry_used_in_fk=False,
        all_prior_planar_rmse_and_open_positions_reproduced=True,forecasts=len(scores),
        limitations=['Gripper-frame FK, not measured block motion, contact or robot success.','Opening-position statistics are conditional; models open on different subsets. Paired both-open comparisons saved separately.',
            'No opening inside the finite chunk does not prove no later opening.','In-sample observations, fixed URDF and one noise seed per context.'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'validation.json').write_text(json.dumps(checks,indent=2));(out/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    print(summary[summary.color=='ALL_POOLED'][['model','episodes','near_release_over10_count','near_release_over20_count','chunk_over10_count','chunk_over20_count','chunk_planar_peak_mm_p95','chunk_planar_peak_mm_max','open_count','no_open_count','open_planar_vs_demo_release_mm_mean','open_height_vs_demo_release_mm_mean']].round(3).to_string(index=False))


if __name__=='__main__':main()
