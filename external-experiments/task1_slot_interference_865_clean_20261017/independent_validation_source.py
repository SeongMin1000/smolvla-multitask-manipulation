"""Independent saved-forecast validation and qualified local-effect summary."""
import json
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path('/home/eslab/lerobot')
sys.path.insert(0,str(ROOT/'project/scripts/tools'))
from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_transport_direction import table
from diagnose_smolvla_full_descent import digest

out=ROOT/'var/research/task1_slot_interference_865_clean_20261017'
parser=argparse.ArgumentParser()
parser.add_argument('--partial',action='store_true')
args=parser.parse_args()
if not args.partial:assert (out/'COMPLETE').exists()
manifest=json.loads((out/'manifest.json').read_text())
if args.partial:
    manifest['plan']=[c for c in manifest['plan'] if (out/f'condition_{c["condition"]:03d}_actions.npz').exists()][:-1]
raw_scores=pd.read_csv(out/'episode_scores.csv')
scored=raw_scores.set_index(['condition','candidate','task','protocol','episode','noise_draw'])
raw=table(Path(manifest['data_root']))
reserved=manifest['reserved_probe_episodes']
raw=raw[raw.episode_index.isin(reserved['Task2'])]
parts={int(ep):np.stack(part.sort_values('frame_index').action) for ep,part in raw.groupby('episode_index')}
geometry=json.loads((ROOT/'outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation/validation.json').read_text())
fk=URDFFK(geometry['urdf']);normal=np.asarray(manifest['table_plane_normal'])
maximum_error=0.;checked=0;baseline_by_color={}
g=pd.read_csv(out/'update_geometry.csv').set_index('condition')
for item in manifest['plan']:
    condition=item['condition'];color=item['color']
    for task in ['Task1','Task2']:
        assert not ({c['episode'] for c in item[task]} & set(reserved[task]))
        assert all(0<=c['episode']<575 for c in item[task])
    contexts=manifest['probe_contexts'][color]
    with np.load(out/f'condition_{condition:03d}_actions.npz') as forecasts:
        before=forecasts['BASELINE']
        if color not in baseline_by_color:baseline_by_color[color]=before.copy()
        else:assert np.array_equal(before,baseline_by_color[color])
        if not g.loc[condition,'conflict']:
            assert np.array_equal(forecasts['MIX'],forecasts['PCGRAD'])
        for candidate in forecasts.files:
            predictions=forecasts[candidate]
            assert predictions.shape==(len(contexts),50,6) and np.isfinite(predictions).all()
            groups={}
            for p,c in zip(predictions,contexts,strict=True):
                if c['task']!='Task2':continue
                offset=c['release_frame']-c['frame']
                begin=max(0,offset-14) if c['protocol']=='release_chunk' else 0
                end=offset+1 if c['protocol']=='release_chunk' else c['horizon']
                reference=parts[c['episode']][c['frame']+begin:c['frame']+end]
                difference=(fk.points(p[begin:end])-fk.points(reference))*1000
                vector=np.asarray(manifest['slots'][color])-fk.points(parts[c['episode']][c['release_frame']])
                vector-=normal*(vector@normal)
                assert np.linalg.norm(vector)>.005
                direction=vector/np.linalg.norm(vector)
                along=difference@direction
                planar=difference-(difference@normal)[:,None]*normal[None,:]
                key=c['protocol'],c['episode'],c['noise_draw']
                groups.setdefault(key,[]).append((c['frame']+begin,along,planar,c))
            for (protocol,episode,draw),values in groups.items():
                values.sort(key=lambda v:v[0]);along=np.concatenate([v[1] for v in values])
                planar=np.concatenate([v[2] for v in values])
                if protocol=='full_descent_refresh':
                    frames=np.concatenate([np.arange(v[0],v[0]+len(v[1])) for v in values])
                    assert np.array_equal(frames,np.arange(values[0][3]['start_frame'],values[0][3]['release_frame']+1))
                expected=dict(signed_slot_mm=float(along.mean()),
                    positive_slot_mm=float(((np.abs(along)+along)/2).mean()),
                    peak_positive_slot_mm=float(max(0,along.max())),
                    planar_rmse_mm=float(np.sqrt(np.mean(np.sum(planar**2,axis=1)))),
                    slot_ge10=float((along>=10).any()),slot_ge20=float((along>=20).any()),
                    slot_ge10_3frames=float((np.convolve((along>=10).astype(int),np.ones(3,int),'valid')>=3).any()))
                actual=scored.loc[(condition,candidate,'Task2',protocol,episode,draw)]
                for metric,value in expected.items():
                    assert np.isclose(value,actual[metric],atol=1e-9,rtol=1e-10),(condition,candidate,metric,value,actual[metric])
                    maximum_error=max(maximum_error,abs(value-actual[metric]))
                checked+=1

# Ensure smaller-LR sensitivity used identical gradients and update examples.
for item in manifest['plan']:
    if item['lr']!=1e-7:continue
    main=next(v for v in manifest['plan'] if v['lr']==2e-6 and v['color']==item['color'] and
              v['phase']==item['phase'] and v['repeat']==item['repeat'])
    assert item['Task1']==main['Task1'] and item['Task2']==main['Task2']
    for metric in ['cosine','update_loss_T1','update_loss_T2']:
        assert np.isclose(g.loc[item['condition'],metric],g.loc[main['condition'],metric],rtol=0,atol=1e-10)
assert digest(Path(manifest['base'])/'model.safetensors')==manifest['base_weight_sha256']
if args.partial:
    partial=dict(conditions=len(manifest['plan']),checked_Task2_episode_noise_scores=checked,
        maximum_metric_difference=maximum_error,baseline_forecasts_identical=True,
        nonconflicting_PCGrad_equals_MIX=True,update_probe_episodes_disjoint=True)
    (out/'independent_partial_validation.json').write_text(json.dumps(partial,indent=2)+'\n')
    print(json.dumps(partial,indent=2));sys.exit(0)
g['T1_only_learned_own_batch']=g.update_Task1_after_T1_ONLY < g.update_loss_T1
g['T2_only_learned_own_batch']=g.update_Task2_after_T2_ONLY < g.update_loss_T2
g.reset_index().to_csv(out/'optimizer_step_quality.csv',index=False)
changes=pd.read_csv(out/'paired_condition_changes.csv')
focus=changes[(changes.task=='Task2')&(changes.protocol=='full_descent_refresh')]
counts=[]
for lr,part in focus.groupby('lr'):
    one=part[(part.candidate=='T1_ONLY')&(part.reference=='BASELINE')].set_index('condition')
    mix=part[(part.candidate=='MIX')&(part.reference=='BASELINE')].set_index('condition')
    pc=part[(part.candidate=='PCGRAD')&(part.reference=='MIX')].set_index('condition')
    valid=g.loc[one.index,'T1_only_learned_own_batch']
    probe_learned=g.loc[one.index,'probe_Task1_after_T1_ONLY'] < g.loc[one.index,'probe_Task1_before']
    conflict=g.loc[one.index,'conflict']
    for tolerance in [1e-4,.1]:
        harm=one.positive_slot_mm>tolerance
        badmix=mix.positive_slot_mm>tolerance
        helped=pc.positive_slot_mm < -tolerance
        counts.append(dict(lr=lr,tolerance_mm=tolerance,conditions=len(one),
            T1_own_batch_loss_decreased=int(valid.sum()),
            T1_own_loss_down_and_slot_bias_up=int((valid&harm).sum()),
            T1_own_and_probe_loss_down_and_slot_bias_up=int((valid&probe_learned&harm).sum()),
            T1_harm_with_negative_cosine=int((valid&harm&conflict).sum()),
            T1_harm_with_nonnegative_cosine=int((valid&harm&~conflict).sum()),
            T1_own_loss_down_and_both_slot_and_planar_error_up=int((valid&harm&(one.planar_rmse_mm>tolerance)).sum()),
            T1_harm_and_MIX_harm=int((valid&harm&badmix).sum()),
            PCGrad_improves_MIX_in_those_cases=int((valid&harm&badmix&helped).sum()),
            PCGrad_restores_baseline_in_those_cases=int((valid&harm&badmix&((mix.positive_slot_mm+pc.positive_slot_mm)<=tolerance)).sum()),
            PCGrad_better_than_MIX=int(helped.sum()),PCGrad_worse_than_MIX=int((pc.positive_slot_mm>tolerance).sum())))
pd.DataFrame(counts).to_csv(out/'qualified_condition_counts.csv',index=False)
color=pd.read_csv(out/'paired_by_color.csv')
key=color[(color.task=='Task2')&(color.protocol=='full_descent_refresh')][[
    'lr','color','candidate','reference','positive_slot_mm','signed_slot_mm','peak_positive_slot_mm','planar_rmse_mm']]
key.to_csv(out/'key_results.csv',index=False)
write=dict(original_checkpoints_unchanged=True,baseline_forecasts_identical_across_conditions=True,
           nonconflicting_PCGrad_equals_MIX=True,all_update_probe_episodes_disjoint=True,
           independent_Task2_episode_noise_scores_checked=checked,
           independent_max_metric_difference=maximum_error,
           smaller_LR_gradients_identical_to_main=True,condition_quality_counts=counts,
           caution='Condition counts are local repeated interventions, not independent physical success trials. Original865 used fullFT; this intervention is expert-only with freshAdam.')
(out/'independent_validation.json').write_text(json.dumps(write,indent=2)+'\n')
(out/'independent_validation_source.py').write_bytes(Path(__file__).read_bytes())
print(pd.DataFrame(counts).to_string(index=False))
print(key.round(6).to_string(index=False))
