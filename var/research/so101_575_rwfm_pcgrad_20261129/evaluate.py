"""Fixed recorded release forecasts and matched Task2 probes for historical checkpoints."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

out = Path(__file__).resolve().parent
root = out.parents[2]
sys.path.insert(0, str(root / 'project/scripts/train'))
import so101_330_task2_ablation as ab
from analyze_smolvla_descent_slot_direction import URDFFK
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.collate import lerobot_collate_fn
from train_smolvla_575_fullft_pcgrad_pair import prepare

ref = ab.RESEARCH / '575_task1_center_bias_100ep_20261117'
info = json.loads((ref/'manifest.json').read_text())
historical = json.loads((root/'outputs/descent_only_dense_865_755_on_off_20261015/checkpoint_fingerprints.json').read_text())
paths = {'575': Path(info['checkpoint']), **{k:Path(v['path']) for k,v in historical.items()}}
paths['725_ON'] = root/'outputs/train/smolvla_865base_rwfm725_samecolor_pcgrad_expertonly_30k/checkpoints/020000/pretrained_model'
geom = info['geometry']
fk = URDFFK(geom['urdf'])
plane = np.eye(3) - np.outer(geom['table_plane_normal'], geom['table_plane_normal'])
centers = pd.read_csv(ref/'target_references.csv').query('offset == 0').set_index(['task','color'])

def run(sweep):
    ab.configure()
    models = {}
    for name, path in paths.items():
        if sweep and name not in ('575','755_ON'):
            continue
        policy = load_policy_preserving_checkpoint_dtype(path, 'cuda').float().eval()
        models[name] = (policy,*make_pre_post_processors(policy.config,pretrained_path=str(path)))
    results = []
    for source in (['later','original'] if sweep else ['later','original','stack']):
        experiment = ab.RESEARCH/'descent_correction_20261122'
        if source=='stack':
            cycles = pd.read_csv(ab.RESEARCH/'575_demo_placement_audit_20261122/all_cycles.csv').query('task==2')
            eps = np.random.default_rng(ab.SEED).choice(np.sort(cycles.episode.unique()),12,replace=False)
            plan = cycles[cycles.episode.isin(eps)].sort_values(['episode','release']).rename(columns={'episode':'ep'})
            plan['seed'] = -1
            assert len(plan)==60
        else:
            plan = pd.read_csv(experiment/('added_release.csv' if source=='later' else 'real_release.csv'))
        data_path = ab.LATER if source=='later' else ab.DATA
        ds = ab.dataset(data_path)
        starts = pd.read_parquet(data_path/'meta/episodes').set_index('episode_index').dataset_from_index
        records = []
        for r in plan.itertuples():
            if sweep and r.release<90: continue
            slot = source=='stack'
            tgt = centers.loc[('Task1' if slot else 'Task2',r.color),['x_m','y_m','z_m']].to_numpy(float)
            start = int(starts.loc[r.ep])
            release = ds[start+r.release]['action'][0].numpy()
            axis = (tgt-fk.points(release))@plane
            axis /= np.linalg.norm(axis)
            for lead in ([90,60,30] if sweep else [29]):
                records.append((r.ep,r.color,r.release,r.seed,lead,start+r.release-lead,axis))
        batch_size = 4 if source=='stack' else 8
        loader = DataLoader(Subset(ds,[r[5] for r in records]),batch_size=batch_size,collate_fn=lerobot_collate_fn,
                            num_workers=2,prefetch_factor=1)
        for i,raw in enumerate(loader):
            if sweep and i % 12 == 0:
                print(source, i * batch_size, '/', len(records), flush=True)
            first=i*batch_size
            group=records[first:first+len(raw['action'])]
            truth=raw['action'].numpy()
            assert all((int(raw['episode_index'][j]),int(raw['frame_index'][j]))==(r[0],r[2]-r[4]) for j,r in enumerate(group))
            assert not raw['action_is_pad'][:,:16 if sweep else 30].any()
            assert (raw['task_index']==(1 if source=='stack' else 0)).all() if source!='later' else True
            axes=np.stack([r[6] for r in group])
            origin=fk.points(raw['observation.state'].numpy())
            def endpoint(actions):
                return fk.points(actions[:,15]) if sweep else fk.points(actions[:,25:30]).mean(axis=1)
            target=endpoint(truth)
            demo=((target-origin)*axes).sum(axis=1)*1000
            if source=='stack':
                torch.manual_seed(3_000_000+first)
                sampler=next(iter(models.values()))[0].model
                noise=sampler.sample_noise((len(group),50,32),'cuda')
                phase=sampler.sample_time(len(group),'cuda')
            else:
                noise=torch.stack([torch.randn((50,32),generator=torch.Generator().manual_seed(int(r[3]))) for r in group]).cuda()
            for name,(policy,pre,post) in models.items():
                batch=prepare(raw,pre)
                fm=np.full(len(group),np.nan)
                if source=='stack':
                    losses,_=policy(batch,noise=noise.clone(),time=phase.clone(),reduction='none')
                    fm=losses.cpu().numpy()
                batch.pop('action')
                policy.reset()
                end=endpoint(post(policy.predict_action_chunk(batch,noise=noise.clone())).cpu().numpy())
                delta=(end-target)*1000
                for j,(ep,color,release,seed,lead,_,_) in enumerate(group):
                    err=float(delta[j]@axes[j])
                    results.append(dict(source=source,ep=ep,color=color,release=release,lead=lead,model=name,
                                        demo_mm=demo[j],motion_mm=demo[j]+err,error_mm=err,
                                        planar_mm=np.linalg.norm(delta[j]@plane),error3d_mm=np.linalg.norm(delta[j]),fm=fm[j]))
        print(source,len(records),'scenes evaluated per checkpoint',flush=True)
        pd.DataFrame(results).to_csv(out/('sweep.csv' if sweep else 'predictions.csv'),index=False)
    if not sweep:
        df=pd.DataFrame(results).query("model=='575' and source!='stack'")
        archive=pd.read_csv(ab.RESEARCH/'so101_575_release_motion_20261127/from_observed_start.csv')
        check=df.merge(archive,on=['source','ep','color'],validate='one_to_one')
        diff=(check.motion_mm-check.joint575_mm).abs().max()
        assert len(check)==270 and diff<.05, (len(check),diff)
        print('575 reproduced, maximum discrepancy (mm)',diff)
    (out/('sweep_complete.json' if sweep else 'complete.json')).write_text(json.dumps({k:str(paths[k]) for k in models},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--sweep',action='store_true')
    with torch.inference_mode():run(p.parse_args().sweep)
