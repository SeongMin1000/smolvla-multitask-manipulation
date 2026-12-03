"""Independent scalar aggregation from saved prompt-paired joint forecasts."""
import collections
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path('/home/eslab/lerobot');sys.path.insert(0,str(ROOT/'project/scripts/tools'))
from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_gradient_conflict import resolve_local_path

out=ROOT/'var/research/task_prompt_conditioning_20261019'
assert (out/'COMPLETE').exists()
m=json.loads((out/'manifest.json').read_text());groups=m['groups']
pair=ROOT/'outputs/train/smolvla_575base_original865_fullft_pcgrad_pair_10k_20261019'
parent=json.loads((pair/'experiment_manifest.json').read_text())
roots=dict(original=Path(parent['data_root']),later=resolve_local_path('eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged'))
want={name:set() for name in roots}
for g in groups.values():
    for c in g:
        if c['task']=='Task2':want[c['dataset']].add(c['episode'])
parts={}
for name,root in roots.items():
    frames=[]
    for path in root.glob('data/**/*.parquet'):
        f=pd.read_parquet(path,columns=['episode_index','frame_index','action']);f=f[f.episode_index.isin(want[name])]
        if len(f):frames.append(f)
    f=pd.concat(frames,ignore_index=True)
    parts[name]={int(ep):np.stack(p.sort_values('frame_index').action) for ep,p in f.groupby('episode_index')}
fk=URDFFK(m['geometry']['urdf']);n=np.array(m['geometry']['normal']);projection=np.eye(3)-np.outer(n,n)
geometry=ROOT/'outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation'
slots={(x.source,x.color):np.array([x.x_m,x.y_m,x.z_m]) for x in pd.read_csv(geometry/'task1_slot_references.csv').itertuples() if x.tcp_local_z_offset_m==0}
rows=[]
for precision in m['precision_conditions']:
    for model in m['models']:
        p1=np.load(out/f'{precision}_{model}_Task1_actions.npz')
        p2=np.load(out/f'{precision}_{model}_Task2_actions.npz')
        bucket=collections.defaultdict(list)
        for name,group in groups.items():
            for i,c in enumerate(group):
                if c['task']!='Task2':continue
                truth=parts[c['dataset']][c['episode']]
                delta=c['release_frame']-c['frame']
                a=max(0,delta-14) if c['protocol']=='release_chunk' else 0
                b=delta+1 if c['protocol']=='release_chunk' else c['horizon']
                x1=fk.points(p1[name][i,a:b]);x2=fk.points(p2[name][i,a:b]);y=fk.points(truth[c['frame']+a:c['frame']+b])
                slot=slots[('clean' if c['source']=='clean' else 'branch',c['color'])]
                axis=projection@(slot-fk.points(truth[c['release_frame']]))
                assert np.linalg.norm(axis)>.005;axis=axis/np.linalg.norm(axis)
                e1=(x1-y)@projection*1000;e2=(x2-y)@projection*1000
                between=(x1-x2)@projection*1000
                d1=np.linalg.norm((x1-slot)@projection,axis=1)*1000
                d2=np.linalg.norm((x2-slot)@projection,axis=1)*1000
                key=c['source'],c['protocol'],c['episode'],c['color'],c['noise_draw']
                bucket[key].append((c['frame']+a,e1,e2,between,d1,d2,axis))
        for (source,protocol,episode,color,draw),v in bucket.items():
            v.sort(key=lambda x:x[0])
            e1,e2,between,d1,d2=[np.concatenate([x[j] for x in v]) for j in [1,2,3,4,5]]
            axis=v[0][6];a1=e1@axis;a2=e2@axis
            sustained=[]
            for along in [a1,a2]:
                flags=along>=10
                sustained.append(float(any(np.all(flags[i:i+3]) for i in range(max(0,len(flags)-2)))))
            rows.append(dict(precision=precision,model=model,source=source,observed_task='Task2',protocol=protocol,
                episode=episode,color=color,noise_draw=draw,prompt_shift_toward_slot_mm=float((between@axis).mean()),
                prompt_response_rms_mm=float(np.sqrt(np.mean(np.sum(between**2,axis=1)))),
                task2_positive_slot_mm=float(np.mean(np.clip(a2,0,None))),
                task1_positive_slot_mm=float(np.mean(np.clip(a1,0,None))),
                task2_planar_rmse_mm=float(np.sqrt(np.mean(np.sum(e2**2,axis=1)))),
                task1_distance_to_slot_mm=float(d1.mean()),task2_distance_to_slot_mm=float(d2.mean()),
                task2_closer_to_slot_than_demo_fraction=float(np.mean(d2<np.linalg.norm(e2,axis=1))),
                task2_slot_ge10_3frames=sustained[1],task1_slot_ge10_3frames=sustained[0]))
frame=pd.DataFrame(rows);reference=pd.read_csv(out/'episode_noise_scores.csv');reference=reference[reference.observed_task=='Task2']
keys=['precision','model','source','observed_task','protocol','episode','color','noise_draw']
checked=frame.merge(reference,on=keys,suffixes=('_ind','_saved'),validate='one_to_one')
assert len(checked)==len(reference)==len(frame)
metrics=[c for c in frame if c not in keys]
errors={k:float((checked[k+'_ind']-checked[k+'_saved']).abs().max()) for k in metrics}
assert max(errors.values())<1e-8,errors
validation=dict(independently_verified_task2_episode_noise_rows=len(checked),max_metric_discrepancies=errors,
    from_saved_raw_joint_forecasts=True,no_gpu_rerun=True)
(out/'independent_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
(out/'independent_validation_source.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps(validation,indent=2))
