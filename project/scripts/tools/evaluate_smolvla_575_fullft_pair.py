#!/usr/bin/env python3
"""Fixed recorded-observation/FK diagnostics for the575 fullFT pair."""

import argparse
import copy
import gc
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT=Path('/home/eslab/lerobot')
sys.path.insert(1,str(ROOT/'project/scripts/tools'))
from probe_smolvla_865_component_rollback import score,METRICS
from analyze_smolvla_transport_direction import table
from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_gradient_conflict import prepare_torch_batch,resolve_local_path
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--baseline',action='store_true')
    parser.add_argument('--arm',choices=['OFF','GLOBAL'])
    args=parser.parse_args()
    assert bool(args.baseline) != bool(args.arm)
    root=args.experiment;out=root/'evaluation';out.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',force=True)
    torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False
    manifest=json.loads((root/'experiment_manifest.json').read_text())
    old=json.loads((ROOT/'var/research/865_history_probe_20261017/manifest.json').read_text())
    original=json.loads((ROOT/'var/research/865_components_original_task2_20261017/manifest.json').read_text())
    groups=copy.deepcopy(old['groups']);groups['original_Task2']=copy.deepcopy(original['contexts'])
    data=Path(manifest['data_root'])
    raw=table(data)
    parts_original={int(ep):np.stack(p.sort_values('frame_index').action) for ep,p in raw.groupby('episode_index')}
    episodes=pd.read_parquet(data/'meta/episodes/chunk-000/file-000.parquet').set_index('episode_index')
    later_id='eslab1234/smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged'
    later_root=resolve_local_path(later_id);later=table(later_root)
    parts=dict(clean={ep:a for ep,a in parts_original.items() if ep<575},
        Task1_branch={ep-625:a for ep,a in parts_original.items() if 625<=ep<745},
        Original865_Task2={ep:a for ep,a in parts_original.items() if 745<=ep<865},
        Task2_later_branch={int(ep):np.stack(p.sort_values('frame_index').action) for ep,p in later.groupby('episode_index')})
    del raw,later,parts_original
    datasets=dict(original=LeRobotDataset(manifest['dataset'],root=data,return_uint8=True),
        later=LeRobotDataset(later_id,root=later_root,return_uint8=True))
    contexts=[c for group in groups.values() for c in group]
    excluded=set(manifest['excluded_episodes'])
    cache={}
    for c in contexts:
        if c['source']=='Task2_later_branch':
            c['dataset']='later';c['load_index']=c['index']
        else:
            ep=c['episode']+(625 if c['source']=='Task1_branch' else 0)
            assert ep in excluded,(c['source'],ep)
            c['dataset']='original';c['load_index']=int(episodes.loc[ep,'dataset_from_index'])+c['frame']
        key=c['dataset'],c['load_index']
        if key not in cache:
            sample=datasets[c['dataset']][c['load_index']]
            assert int(sample['frame_index'])==c['frame']
            truth=parts[c['source']][c['episode']][c['frame']]
            assert np.allclose(sample['action'].numpy(),truth,atol=1e-5)
            sample.pop('action',None);cache[key]=sample
    protocol=dict(groups=groups,excluded_from_new_training=True,
        precision='All weights FP32, BF16 autocast, same for baseline and trained checkpoints',
        limitations=manifest['limitations'])
    plan_path=out/'fixed_evaluation_plan.json'
    if plan_path.exists():assert json.loads(plan_path.read_text())==protocol
    else:plan_path.write_text(json.dumps(protocol,indent=2)+'\n')
    geometry=ROOT/'outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation'
    geo=json.loads((geometry/'validation.json').read_text());fk=URDFFK(geo['urdf'])
    normal=np.asarray(geo['table_plane_normal']);plane=np.eye(3)-np.outer(normal,normal)
    slot_frame=pd.read_csv(geometry/'task1_slot_references.csv')
    slots={(r.source,r.color):np.array([r.x_m,r.y_m,r.z_m]) for r in slot_frame.itertuples() if r.tcp_local_z_offset_m==0}
    cases=[('BASE575',Path(manifest['parent']))] if args.baseline else [
        (args.arm+f'_{step:06d}',root/args.arm/'checkpoints'/f'{step:06d}'/'pretrained_model') for step in manifest['save_steps']]
    logging.info('Fixed evaluation: %d contexts, %d unique images; cases=%s',len(contexts),len(cache),[x[0] for x in cases])
    for label,checkpoint in cases:
        policy=load_policy_preserving_checkpoint_dtype(checkpoint,'cuda').float().eval();policy.requires_grad_(False)
        cfg=PreTrainedConfig.from_pretrained(manifest['processor'])
        for key in ('input_features','output_features','normalization_mapping'):
            setattr(policy.config,key,copy.deepcopy(getattr(cfg,key)))
        processor,post=make_pre_post_processors(policy_cfg=policy.config,pretrained_path=manifest['processor'])
        forecasts={}
        for group,current in groups.items():
            outputs=[]
            for first in range(0,len(current),8):
                chunk=current[first:first+8]
                batch=prepare_torch_batch([cache[(c['dataset'],c['load_index'])] for c in chunk],processor,torch.device('cuda'))
                noise=torch.stack([torch.randn(50,32,generator=torch.Generator().manual_seed(c['seed'])) for c in chunk]).cuda()
                policy.reset()
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    pred=post(policy.predict_action_chunk(batch,noise=noise)).float().cpu().numpy()
                assert np.isfinite(pred).all();outputs.append(pred)
            forecasts[group]=np.concatenate(outputs)
        np.savez_compressed(out/(label+'_actions.npz'),**forecasts)
        rows=score(label,groups,forecasts,parts,fk,plane,slots)
        frame=pd.DataFrame(rows);frame.to_csv(out/(label+'_episode_noise.csv'),index=False)
        logging.info('%s evaluation complete',label)
        del policy,processor,post,forecasts;gc.collect();torch.cuda.empty_cache()
    all_frames=pd.concat([pd.read_csv(p) for p in sorted(out.glob('*_episode_noise.csv'))],ignore_index=True)
    episode=all_frames.groupby(['model','source','task','protocol','episode','color'],as_index=False)[METRICS].mean()
    episode.to_csv(out/'episode_scores.csv',index=False)
    colors=episode.groupby(['model','source','task','protocol','color'],as_index=False)[METRICS].mean()
    colors.to_csv(out/'summary_by_color.csv',index=False)
    colors.groupby(['model','source','task','protocol'],as_index=False)[METRICS].mean().to_csv(out/'summary_macro.csv',index=False)
    (out/('BASELINE_COMPLETE' if args.baseline else args.arm+'_COMPLETE')).write_text('Fixed recorded-observation evaluation complete.\n')


if __name__=='__main__':
    main()
