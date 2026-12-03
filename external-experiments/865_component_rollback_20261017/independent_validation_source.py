"""Independent raw-forecast geometry validation of matched component swaps."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path('/home/eslab/lerobot');sys.path.insert(0,str(ROOT/'project/scripts/tools'))
from analyze_smolvla_gradient_conflict import resolve_local_path
from analyze_smolvla_transport_direction import table
from analyze_smolvla_descent_slot_direction import URDFFK
from evaluate_smolvla_task1_retention import CLEAN_ID,BRANCH_ID

parser=argparse.ArgumentParser();parser.add_argument('--partial',action='store_true');args=parser.parse_args()
out=ROOT/'var/research/865_component_rollback_20261017'
if not args.partial:assert (out/'COMPLETE').exists()
m=json.loads((out/'manifest.json').read_text());groups=m['groups']
cases=[c for c in m['cases'] if (out/(c['label']+'_actions.npz')).exists()]
if args.partial:cases=cases[:-1]
else:assert len(cases)==len(m['cases'])==16
ids={'clean':CLEAN_ID,'Task1_branch':BRANCH_ID,'Task2_later_branch':'eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged'}
parts={}
for source,identifier in ids.items():
    root=Path(identifier) if source=='clean' else resolve_local_path(identifier)
    raw=table(root);wanted={c['episode'] for contexts in groups.values() for c in contexts if c['source']==source}
    parts[source]={int(ep):np.stack(p.sort_values('frame_index').action) for ep,p in raw[raw.episode_index.isin(wanted)].groupby('episode_index')}
geo=ROOT/'outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation'
meta=json.loads((geo/'validation.json').read_text());normal=np.asarray(meta['table_plane_normal']);fk=URDFFK(meta['urdf'])
slotframe=pd.read_csv(geo/'task1_slot_references.csv');slots={(r.source,r.color):np.array([r.x_m,r.y_m,r.z_m]) for r in slotframe.itertuples() if r.tcp_local_z_offset_m==0}
rows=[]
for case in cases:
    label=case['label'];grouped={}
    with np.load(out/(label+'_actions.npz')) as saved:
        assert set(saved.files)==set(groups)
        for group,contexts in groups.items():
            assert saved[group].shape==(len(contexts),50,6) and np.isfinite(saved[group]).all()
            for c,pred in zip(contexts,saved[group],strict=True):
                offset=c['release_frame']-c['frame'];first=max(0,offset-14) if c['protocol']=='release_chunk' else 0
                last=offset+1 if c['protocol']=='release_chunk' else c['horizon'];a=parts[c['source']][c['episode']]
                xyz=(fk.points(pred[first:last])-fk.points(a[c['frame']+first:c['frame']+last]))*1000
                planar=xyz-(xyz@normal)[:,None]*normal[None,:]
                if c['task']=='Task2':
                    axis=slots[('clean' if c['source']=='clean' else 'branch',c['color'])]-fk.points(a[c['release_frame']])
                    axis-=normal*(axis@normal);assert np.linalg.norm(axis)>.005;axis/=np.linalg.norm(axis);along=xyz@axis
                else:along=np.full(len(xyz),np.nan)
                key=c['source'],c['task'],c['protocol'],c['episode'],c['color'],c['noise_draw']
                grouped.setdefault(key,[]).append((c['frame']+first,along,planar,c))
    for (source,task,protocol,episode,color,draw),values in grouped.items():
        values.sort(key=lambda v:v[0]);along=np.concatenate([v[1] for v in values]);planar=np.concatenate([v[2] for v in values])
        if protocol=='full_descent_refresh':
            frames=np.concatenate([np.arange(v[0],v[0]+len(v[1])) for v in values])
            assert np.array_equal(frames,np.arange(values[0][3]['start_frame'],values[0][3]['release_frame']+1))
        metrics=dict(planar_rmse_mm=float(np.sqrt(np.mean(np.sum(planar**2,axis=1)))))
        if task=='Task2':metrics.update(positive_slot_mm=float(np.mean((np.abs(along)+along)/2)),signed_slot_mm=float(along.mean()),
            peak_positive_slot_mm=float(max(0,along.max())),slot_ge10=float((along>=10).any()),slot_ge20=float((along>=20).any()),
            slot_ge10_3frames=float((np.convolve((along>=10).astype(int),np.ones(3,int),'valid')>=3).any()),
            excess_slotward_motion_mm=float(along[-min(5,len(along)):].mean()-along[:min(5,len(along))].mean()))
        rows.append(dict(model=label,source=source,task=task,protocol=protocol,episode=episode,color=color,noise_draw=draw,**metrics))
frame=pd.DataFrame(rows);keys=['model','source','task','protocol','episode','color','noise_draw']
original=pd.read_csv(out/'episode_noise_scores.csv');original=original[original.model.isin([c['label'] for c in cases])].set_index(keys)
independent=frame.set_index(keys);assert set(original.index)==set(independent.index)
metrics=['positive_slot_mm','signed_slot_mm','peak_positive_slot_mm','planar_rmse_mm','slot_ge10','slot_ge20','slot_ge10_3frames','excess_slotward_motion_mm'];maximum=0.
for metric in metrics:
    x=original[metric];y=independent.loc[x.index,metric];valid=x.notna()
    assert np.allclose(x[valid],y[valid],atol=1e-9,rtol=1e-10),metric
    maximum=max(maximum,float((x[valid]-y[valid]).abs().max()))
validation=dict(cases=len(cases),independent_episode_noise_scores=len(independent),maximum_metric_difference=maximum,
    all_forecasts_finite=True,full_descent_frame_coverage_exact=True)
if args.partial:
    (out/'independent_partial_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    print(json.dumps(validation,indent=2));sys.exit(0)
frame.to_csv(out/'independent_episode_noise_scores.csv',index=False)
episode=frame.groupby(['model','source','task','protocol','episode','color'],as_index=False)[metrics].mean()
summary=episode.groupby(['model','source','task','protocol','color'],as_index=False)[metrics].mean()
def metric(label,source,task,protocol,colors,value):
    p=summary[(summary.model==label)&(summary.source==source)&(summary.task==task)&(summary.protocol==protocol)&summary.color.isin(colors)]
    return float(p[value].mean())
directions=[]
for c in ['VISION','VLM','EXPERT','STATE','ACTION_OUT','ACTION_INPUT_TIME']:
    for source in ['clean','Task2_later_branch']:
        row=dict(component=c,source=source)
        for prefix,label,reference in [('rollback','ROLLBACK_'+c,'BASE865'),('insertion','INSERT_'+c,'ALL575')]:
            for value in ['positive_slot_mm','planar_rmse_mm','peak_positive_slot_mm']:
                row[prefix+'_RG_'+value]=metric(label,source,'Task2','full_descent_refresh',['Red','Green'],value)-metric(reference,source,'Task2','full_descent_refresh',['Red','Green'],value)
            row[prefix+'_Task1_planar_delta_mm']=metric(label,'Task1_branch','Task1','release_chunk',['Red','Yellow','Wood','Green','Blue'],'planar_rmse_mm')-metric(reference,'Task1_branch','Task1','release_chunk',['Red','Yellow','Wood','Green','Blue'],'planar_rmse_mm')
        row['opposing_directions_for_slot_error']=bool(row['rollback_RG_positive_slot_mm']<0 and row['insertion_RG_positive_slot_mm']>0)
        directions.append(row)
pd.DataFrame(directions).to_csv(out/'reciprocal_component_effects.csv',index=False)
validation.update(source_validation=json.loads((out/'validation.json').read_text()),
    interpretation='Component interventions locate functional sensitivity in fixed backgrounds; coadaptation and task-specific historical gradient causality are unresolved.')
(out/'independent_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
(out/'independent_validation_source.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps(validation,indent=2));print(pd.DataFrame(directions).round(6).to_string(index=False))
