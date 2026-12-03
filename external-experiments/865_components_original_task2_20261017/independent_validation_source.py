"""Independent full-descent geometry rescore on recovered original865 data."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path('/home/eslab/lerobot');sys.path.insert(0,str(ROOT/'project/scripts/tools'))
from analyze_smolvla_transport_direction import table
from analyze_smolvla_descent_slot_direction import URDFFK

out=ROOT/'var/research/865_components_original_task2_20261017';assert (out/'COMPLETE').exists()
m=json.loads((out/'manifest.json').read_text());contexts=m['contexts'];raw=table(Path(m['data_root']))
parts={int(ep):np.stack(p.sort_values('frame_index').action) for ep,p in raw[raw.episode_index.isin({c['episode'] for c in contexts})].groupby('episode_index')}
geo=ROOT/'outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation'
meta=json.loads((geo/'validation.json').read_text());normal=np.asarray(meta['table_plane_normal']);fk=URDFFK(meta['urdf'])
sf=pd.read_csv(geo/'task1_slot_references.csv');slots={r.color:np.array([r.x_m,r.y_m,r.z_m]) for r in sf.itertuples() if r.source=='branch' and r.tcp_local_z_offset_m==0}
rows=[]
for case in m['cases']:
    label=case['label'];predictions=np.load(out/(label+'_actions.npy'));assert predictions.shape==(len(contexts),50,6) and np.isfinite(predictions).all()
    groups={}
    for c,p in zip(contexts,predictions,strict=True):
        offset=c['release_frame']-c['frame'];first=max(0,offset-14) if c['protocol']=='release_chunk' else 0;last=offset+1 if c['protocol']=='release_chunk' else c['horizon']
        a=parts[c['episode']];error=(fk.points(p[first:last])-fk.points(a[c['frame']+first:c['frame']+last]))*1000
        planar=error-(error@normal)[:,None]*normal[None,:]
        axis=slots[c['color']]-fk.points(a[c['release_frame']]);axis-=normal*(axis@normal);assert np.linalg.norm(axis)>.005;axis/=np.linalg.norm(axis)
        groups.setdefault((c['protocol'],c['episode'],c['color'],c['noise_draw']),[]).append((c['frame']+first,error@axis,planar,c))
    for (protocol,episode,color,draw),values in groups.items():
        values.sort(key=lambda v:v[0]);along=np.concatenate([v[1] for v in values]);planar=np.concatenate([v[2] for v in values])
        if protocol=='full_descent_refresh':
            frames=np.concatenate([np.arange(v[0],v[0]+len(v[1])) for v in values]);assert np.array_equal(frames,np.arange(values[0][3]['start_frame'],values[0][3]['release_frame']+1))
        rows.append(dict(model=label,protocol=protocol,episode=episode,color=color,noise_draw=draw,
            positive_slot_mm=float(np.mean((np.abs(along)+along)/2)),signed_slot_mm=float(along.mean()),
            peak_positive_slot_mm=float(max(0,along.max())),planar_rmse_mm=float(np.sqrt(np.mean(np.sum(planar**2,axis=1)))),
            slot_ge10=float((along>=10).any()),slot_ge20=float((along>=20).any()),
            slot_ge10_3frames=float((np.convolve((along>=10).astype(int),np.ones(3,int),'valid')>=3).any()),
            excess_slotward_motion_mm=float(along[-min(5,len(along)):].mean()-along[:min(5,len(along))].mean())))
frame=pd.DataFrame(rows);keys=['model','protocol','episode','color','noise_draw'];original=pd.read_csv(out/'episode_noise_scores.csv').set_index(keys);independent=frame.set_index(keys)
assert set(original.index)==set(independent.index);maximum=0.
metrics=['positive_slot_mm','signed_slot_mm','peak_positive_slot_mm','planar_rmse_mm','slot_ge10','slot_ge20','slot_ge10_3frames','excess_slotward_motion_mm']
for metric in metrics:
    x=original[metric];y=independent.loc[x.index,metric];assert np.allclose(x,y,atol=1e-9,rtol=1e-10),metric;maximum=max(maximum,float((x-y).abs().max()))
frame.to_csv(out/'independent_episode_noise_scores.csv',index=False)
episode=frame.groupby(['model','protocol','episode','color'],as_index=False)[metrics].mean();summary=episode.groupby(['model','protocol','color'],as_index=False)[metrics].mean()
retention=pd.read_csv(ROOT/'var/research/865_component_rollback_20261017/key_results.csv').set_index('model');key=[]
for label,part in summary[summary.protocol=='full_descent_refresh'].groupby('model'):
    row=dict(model=label,Task1_branch_planar_rmse_mm=float(retention.loc[label,'Task1_branch_planar_rmse_mm']))
    for color in ['Red','Yellow','Wood','Green','Blue']:
        colorrow=part[part.color==color].iloc[0]
        row[color+'_slot_mm']=float(colorrow.positive_slot_mm);row[color+'_planar_mm']=float(colorrow.planar_rmse_mm)
    for metric in ['positive_slot_mm','planar_rmse_mm','peak_positive_slot_mm']:
        row['RG_'+metric]=float(part[part.color.isin(['Red','Green'])][metric].mean());row['ALL_'+metric]=float(part[metric].mean())
    key.append(row)
key=pd.DataFrame(key);key.to_csv(out/'key_results.csv',index=False)
validation=dict(checked_episode_noise_scores=len(independent),maximum_metric_difference=maximum,all_forecasts_finite=True,
    full_descent_frames_covered_exactly_once=True,original_source_episode_ranges_verified=True,
    caveat='Training-domain command geometry; color-specific errors and total planar errors must be interpreted jointly. Not a physical task success or Task1-specific historical cause test.')
(out/'independent_validation.json').write_text(json.dumps(validation,indent=2)+'\n');(out/'independent_validation_source.py').write_bytes(Path(__file__).read_bytes())
print(key.round(6).to_string(index=False));print(json.dumps(validation,indent=2))
