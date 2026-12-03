"""Independently rescore saved final forecasts, then compare paired episodes."""
import collections
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path('/home/eslab/lerobot')
sys.path.insert(0,str(ROOT/'project/scripts/tools'))
from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_gradient_conflict import resolve_local_path

r=ROOT/'outputs/train/smolvla_575base_original865_fullft_pcgrad_pair_10k_20261019'
out=r/'comparison';out.mkdir(exist_ok=True)
manifest=json.loads((r/'experiment_manifest.json').read_text())
groups=json.loads((r/'evaluation/fixed_evaluation_plan.json').read_text())['groups']
contexts=[c for g in groups.values() for c in g]
original_wanted={c['episode']+(625 if c['source']=='Task1_branch' else 0) for c in contexts if c['source']!='Task2_later_branch'}
def read_parts(root,wanted):
    blocks=[]
    for path in sorted(Path(root).glob('data/**/*.parquet')):
        frame=pd.read_parquet(path,columns=['episode_index','frame_index','action'])
        frame=frame[frame.episode_index.isin(wanted)]
        if len(frame):blocks.append(frame)
    frame=pd.concat(blocks,ignore_index=True)
    return {int(ep):np.stack(p.sort_values('frame_index').action) for ep,p in frame.groupby('episode_index')}
original=read_parts(manifest['data_root'],original_wanted)
later=read_parts(resolve_local_path('eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged'),
    {c['episode'] for c in contexts if c['source']=='Task2_later_branch'})
geometry=ROOT/'outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation'
g=json.loads((geometry/'validation.json').read_text());fk=URDFFK(g['urdf'])
normal=np.array(g['table_plane_normal']);plane=np.eye(3)-np.outer(normal,normal)
slot_table=pd.read_csv(geometry/'task1_slot_references.csv')
slots={(x.source,x.color):np.array([x.x_m,x.y_m,x.z_m]) for x in slot_table.itertuples() if x.tcp_local_z_offset_m==0}
rows=[]
for label in ['OFF_010000','GLOBAL_010000']:
    predictions=np.load(r/'evaluation'/(label+'_actions.npz'))
    buckets=collections.defaultdict(list)
    for name,plan in groups.items():
        predicted=predictions[name]
        assert len(predicted)==len(plan)
        for c,pred in zip(plan,predicted,strict=True):
            truth=later[c['episode']] if c['source']=='Task2_later_branch' else original[c['episode']+(625 if c['source']=='Task1_branch' else 0)]
            offset=c['release_frame']-c['frame']
            start=max(0,offset-14) if c['protocol']=='release_chunk' else 0
            stop=offset+1 if c['protocol']=='release_chunk' else c['horizon']
            error=(fk.points(pred[start:stop])-fk.points(truth[c['frame']+start:c['frame']+stop]))@plane*1000
            if c['task']=='Task2':
                slot=slots[('clean' if c['source']=='clean' else 'branch',c['color'])]
                axis=plane@(slot-fk.points(truth[c['release_frame']]))
                assert np.linalg.norm(axis)>.005
                along=error@(axis/np.linalg.norm(axis))
            else:along=np.full(len(error),np.nan)
            key=label,c['source'],c['task'],c['protocol'],c['episode'],c['color'],c['noise_draw']
            buckets[key].append((c['frame']+start,error,along,c))
    for key,entries in buckets.items():
        entries.sort(key=lambda v:v[0]);error=np.concatenate([v[1] for v in entries]);along=np.concatenate([v[2] for v in entries])
        label,source,task,protocol,episode,color,draw=key
        if protocol=='full_descent_refresh':
            frames=np.concatenate([np.arange(v[0],v[0]+len(v[1])) for v in entries])
            assert np.array_equal(frames,np.arange(entries[0][3]['start_frame'],entries[0][3]['release_frame']+1))
        runs=longest=0
        for value in along:
            runs=runs+1 if value>=10 else 0;longest=max(longest,runs)
        rows.append(dict(model=label,source=source,task=task,protocol=protocol,episode=episode,color=color,noise_draw=draw,
            planar_rmse_mm=float(np.sqrt(np.square(error).sum(1).mean())),
            positive_slot_mm=float(np.maximum(along,0).mean()),
            slot_ge10_3frames=float(longest>=3) if task=='Task2' else np.nan))
metric=['planar_rmse_mm','positive_slot_mm','slot_ge10_3frames']
independent=pd.DataFrame(rows).groupby(['model','source','task','protocol','episode','color'],as_index=False)[metric].mean()
reference=pd.read_csv(r/'evaluation/episode_scores.csv')
checked=independent.merge(reference,on=['model','source','task','protocol','episode','color'],suffixes=('_ind','_saved'),validate='one_to_one')
discrepancy={m:float((checked[m+'_ind']-checked[m+'_saved']).abs().max()) for m in metric}
assert all(value<1e-9 for value in discrepancy.values()),discrepancy
independent.to_csv(out/'independent_final_episode_scores.csv',index=False)
paired=independent[independent.model=='GLOBAL_010000'].merge(independent[independent.model=='OFF_010000'],
    on=['source','task','protocol','episode','color'],suffixes=('_on','_off'),validate='one_to_one')
comparisons=[];rng=np.random.default_rng(20261019)
for (source,task,protocol),group in paired.groupby(['source','task','protocol']):
    for m in metric:
        if task=='Task1' and m!='planar_rmse_mm':continue
        group=group.copy();group['delta']=group[m+'_on']-group[m+'_off']
        if source=='clean':
            matrix=group.pivot(index='episode',columns='color',values='delta').to_numpy()
            bootstrap=np.mean(matrix[rng.integers(len(matrix),size=(20000,len(matrix)))],axis=(1,2))
        else:
            bootstrap=np.mean([rng.choice(v.delta.to_numpy(),size=(20000,len(v)),replace=True).mean(1) for _,v in group.groupby('color')],axis=0)
        interval=np.quantile(bootstrap,[.025,.975])
        comparisons.append(dict(source=source,task=task,protocol=protocol,metric=m,
            off=group.groupby('color')[m+'_off'].mean().mean(),on=group.groupby('color')[m+'_on'].mean().mean(),
            delta_on_minus_off=group.groupby('color').delta.mean().mean(),ci_low=interval[0],ci_high=interval[1],episodes=group.episode.nunique()))
pd.DataFrame(comparisons).to_csv(out/'paired_comparisons.csv',index=False)
hash_value=hashlib.sha256()
with (Path(manifest['parent'])/'model.safetensors').open('rb') as stream:
    for block in iter(lambda:stream.read(8*1024*1024),b''):hash_value.update(block)
assert hash_value.hexdigest()==manifest['parent_sha256']
summary=dict(independent_episode_noise_entries=len(rows),independent_episode_entries=len(independent),
    max_metric_discrepancies=discrepancy,parent_weights_unchanged=True,
    matched_training_controls=json.loads((r/'main_controls.json').read_text()),
    interpretation='No consistent reduction of Task2 slotward descent error from PCGrad in this10k fullFT pair. Task1 mean RMSE and some total planar errors are lower, without proving the target bias was solved.',
    limitations=['Single training seed and10k prefix of150k schedule; no global ineffectiveness claim.',
        'Bootstrap intervals quantify selected recorded-episode variation, not training-seed or calibration uncertainty; multiple comparisons exploratory.',
        'Some parent-training overlap and fixed normalizer statistics overlap; not strict unseen evaluation.',
        'FK predicted commands under recorded observations, not motor/contact/block rollout or physical success.',
        'Original and later correctedTask2 targets/observation conditions differ; evaluate separately.'])
(out/'validation_and_conclusion.json').write_text(json.dumps(summary,indent=2)+'\n')
(out/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps(summary,indent=2))
