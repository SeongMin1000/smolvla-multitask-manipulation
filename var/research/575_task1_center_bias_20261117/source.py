"""Frozen575 Task1 commanded-position error toward Task2 stacking reference.

Recorded observations only. FK estimates gripper-frame motion, not measured
block placement. Uses original575 episodes and checkpoint-native processors.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from lerobot.grad_project.paths import lerobot_root


def center_metrics(pred_xyz, ref_xyz, target, projection):
    """Signed planar error toward target from this demonstration's release pose."""
    direction = (target - ref_xyz[-1]) @ projection
    distance = np.linalg.norm(direction)
    error = (pred_xyz - ref_xyz) @ projection * 1000
    result = dict(planar_rmse_mm=float(np.sqrt(np.mean(np.sum(error**2, axis=1)))),
                  reference_to_center_mm=float(distance * 1000))
    if distance <= .005:
        return result | dict(signed_center_mm=np.nan, endpoint_center_mm=np.nan,
                             orthogonal_rmse_mm=np.nan, closer_to_center_mm=np.nan)
    axis = direction / distance
    signed = error @ axis
    perpendicular = error - signed[:, None] * axis
    closer = (np.linalg.norm((ref_xyz - target) @ projection, axis=1) -
              np.linalg.norm((pred_xyz - target) @ projection, axis=1)) * 1000
    return result | dict(signed_center_mm=float(signed.mean()), endpoint_center_mm=float(signed[-1]),
                         orthogonal_rmse_mm=float(np.sqrt((perpendicular**2).sum(1).mean())),
                         closer_to_center_mm=float(closer.mean()))


def main():
    import torch
    import pyarrow.dataset as arrow

    root = lerobot_root()
    sys.path.insert(0, str(root / 'project/scripts/tools'))
    from analyze_smolvla_descent_slot_direction import URDFFK
    from analyze_smolvla_transport_direction import release_frame, JOINTS
    from analyze_smolvla_gradient_conflict import prepare_torch_batch
    from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
    from lerobot.grad_project.tools.instruction_loss_probe import sha
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--draws', type=int, default=3)
    parser.add_argument('--seed', type=int, default=20261118)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    (out/'source.py').write_bytes(Path(__file__).read_bytes())
    def write(name, value):
        temp = out/(name+'.tmp'); temp.write_text(json.dumps(value,indent=2));temp.replace(out/name)
    ck = root/'outputs/train/smolvla_multitask_5blocks_v3_575ep_fullft_b16_300k/checkpoints/285000/pretrained_model'
    data_root = root/'eslab1234/smolvla_rwfm_general_masked575_topgrasp_755ep_v1'
    geometry = json.loads((root/'outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation/validation.json').read_text())
    assert sha(Path(geometry['urdf'])) == geometry['urdf_sha256']
    fk = URDFFK(geometry['urdf']); fk_checks = fk.validate()
    normal = np.array(geometry['table_plane_normal'])
    planes = {'table':np.eye(3)-np.outer(normal,normal), 'base_xy':np.diag([1.,1.,0.])}
    offsets = [0., -.02, .02]
    colors = ['Red','Yellow','Wood','Green','Blue']
    ann = json.loads((data_root/'meta/rwfm_learn_segments.json').read_text())['episodes']
    runtime = json.loads(subprocess.check_output(['git','show','71c125aa3:project/config/runtime.json'],cwd=root))
    observe = np.array([runtime['poses']['observe'][k] for k in JOINTS])
    raw = arrow.dataset(data_root/'data',format='parquet').to_table(
        columns=['episode_index','frame_index','index','action','task_index'],
        filter=arrow.field('episode_index') < 575).to_pandas()
    parts = {int(ep):p.sort_values('frame_index') for ep,p in raw.groupby('episode_index')}
    actions = {ep:np.stack(p.action) for ep,p in parts.items()}
    segments=[]
    for ep,a in actions.items():
        assert set(parts[ep].task_index)=={0 if ep<353 else 1}
        for cycle in ann[str(ep)]['cycles']:
            r = release_frame(a,cycle['mask_start_frame'],cycle['mask_end_frame'],observe)
            if r is not None and r-cycle['mask_start_frame']>=14:
                segments.append(dict(episode=ep,color=colors[cycle['cycle_index']-1],
                    task='Task1' if ep<353 else 'Task2',start=cycle['mask_start_frame'],release=r))
    refs={}; refrows=[]
    for offset in offsets:
        refs[offset]={}
        for task in ['Task1','Task2']:
            for color in colors:
                poses=np.stack([actions[s['episode']][s['release']] for s in segments if s['task']==task and s['color']==color])
                points=fk.points(poses,offset); target=np.median(points,axis=0)
                refs[offset][task,color]=target
                refrows.append(dict(offset=offset,task=task,color=color,n=len(points),
                    x_m=target[0],y_m=target[1],z_m=target[2],
                    planar_spread_p95_mm=float(np.quantile(np.linalg.norm((points-target)@planes['table'],axis=1),.95)*1000)))
        refs[offset]['common']=np.median([refs[offset]['Task2',c] for c in colors],axis=0)
    pd.DataFrame(refrows).to_csv(out/'target_references.csv',index=False)
    eligible=sorted(ep for ep in range(353) if sum(s['episode']==ep for s in segments)==5)
    chosen=sorted(np.random.default_rng(args.seed).choice(eligible,args.episodes,replace=False).tolist())
    selected=[s for s in segments if s['episode'] in chosen]
    plans=[]
    for s in selected:
        for protocol,anchor in [('recent15',s['release']-14),('long50',max(s['start'],s['release']-47))]:
            for draw in range(args.draws):
                plans.append(s | dict(protocol=protocol,frame=anchor,index=int(parts[s['episode']].iloc[anchor]['index']),
                    draw=draw,seed=args.seed+100000+s['episode']*100+colors.index(s['color'])*10+draw))
    manifest=dict(config=vars(args)|{'output':str(out)},checkpoint=str(ck),weight_sha256=sha(ck/'model.safetensors'),
        processor_sha256={p.name:sha(p) for p in ck.iterdir() if p.suffix=='.json' or 'processor.safetensors' in p.name},
        data_root=str(data_root),chosen_episodes=chosen,eligible_episodes=len(eligible),plan=plans,
        geometry=geometry,fk_checks=fk_checks,
        reference='Per-color median original Task2 demonstration release gripper-frame positions. Common tower center (median of five color medians), TCP +/-20mm, and baseXY are sensitivity checks.',
        metric='Positive signed error: FK(prediction)-FK(same-time Task1 demo) along demo-release-to-Task2-reference planar axis; score final15 actions through demo gripper>=35 threshold.',
        arithmetic='FP32, eval mode, TF32 off, exact checkpoint native processors, same initial Gaussian noise across recent15/long50 anchors.',
        limitations=['Original training-domain recorded observations, no action feedback, physical motion or success rate.',
            'Heuristic commanded gripper opening threshold, not confirmed contact or release.',
            'Candidate URDF and gripper frame; physical TCP/calibration uncertainty remains.',
            'Color task2 references depend on stack height/orientation; common-center and TCP sensitivity retained.',
            'Bootstrap resamples selected physical episodes after averaging noise, fixed checkpoint/geometry; not training-seed or target-estimation uncertainty.',
            'Task2 observed success is user context; no claim of Task2 failure or cross-task causal interference.'])
    write('manifest.json',manifest)
    torch.set_num_threads(6);torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    print(f'Loading575; {len(chosen)} episodes, {len(plans)} forecasts',flush=True)
    dataset=LeRobotDataset('eslab1234/'+data_root.name,root=data_root,return_uint8=True)
    policy=load_policy_preserving_checkpoint_dtype(ck,'cuda').float().eval();policy.requires_grad_(False)
    pre,post=make_pre_post_processors(policy_cfg=policy.config,pretrained_path=str(ck))
    predictions=np.empty((len(plans),50,6),dtype=np.float32)
    started=time.monotonic()
    for begin in range(0,len(plans),args.batch_size):
        chunk=plans[begin:begin+args.batch_size]; samples=[]
        for c in chunk:
            sample=dataset[c['index']]
            assert int(sample['episode_index'])==c['episode'] and int(sample['frame_index'])==c['frame'] and int(sample['task_index'])==0
            samples.append(sample)
        batch=prepare_torch_batch(samples,pre,torch.device('cuda'));batch.pop('action',None)
        noise=torch.stack([torch.randn(50,32,generator=torch.Generator().manual_seed(c['seed'])) for c in chunk]).cuda()
        policy.reset()
        with torch.inference_mode():
            pred=post(policy.predict_action_chunk(batch,noise=noise)).cpu().numpy()
        assert pred.shape==(len(chunk),50,6) and np.isfinite(pred).all()
        predictions[begin:begin+len(chunk)]=pred
        if begin%40==0:
            print(f'{begin+len(chunk)}/{len(plans)} forecasts, {time.monotonic()-started:.1f}s',flush=True)
            write('status.json',dict(forecasts_done=begin+len(chunk),total=len(plans)))
    np.save(out/'actions.npy',predictions)
    rows=[];pointrows=[]
    for c,pred in zip(plans,predictions,strict=True):
        end=c['release']-c['frame'];start=end-14
        ref=actions[c['episode']][c['release']-14:c['release']+1];local=pred[start:end+1]
        assert len(local)==15
        opens=np.flatnonzero(np.convolve((pred[:,5]>=35).astype(int),np.ones(3,dtype=int),'valid')==3)
        grip=dict(gripper_mae=float(np.abs(local[:,5]-ref[:,5]).mean()),
            predicted_sustained_open=bool(len(opens)),opening_delay_frames=float(opens[0]-end) if len(opens) else np.nan)
        for offset in offsets:
            actual=fk.points(local,offset);truth=fk.points(ref,offset)
            for plane,proj in planes.items():
                for target_kind,target in [('same_color',refs[offset]['Task2',c['color']]),('common',refs[offset]['common'])]:
                    rows.append(dict(episode=c['episode'],color=c['color'],protocol=c['protocol'],draw=c['draw'],offset=offset,
                        plane=plane,target_kind=target_kind,**grip,**center_metrics(actual,truth,target,proj)))
            if offset==0:
                pointrows.append(dict(episode=c['episode'],color=c['color'],protocol=c['protocol'],draw=c['draw'],
                    pred_x=actual[-1,0],pred_y=actual[-1,1],pred_z=actual[-1,2],
                    demo_x=truth[-1,0],demo_y=truth[-1,1],demo_z=truth[-1,2]))
    df=pd.DataFrame(rows);df.to_csv(out/'forecast_scores.csv',index=False);pd.DataFrame(pointrows).to_csv(out/'release_points.csv',index=False)
    keys=['episode','color','protocol','offset','plane','target_kind'];metrics=[k for k in df if k not in keys+['draw']]
    ep=df.groupby(keys,as_index=False)[metrics].mean();ep.to_csv(out/'episode_scores.csv',index=False)
    summary=[];rng=np.random.default_rng(args.seed+900000)
    for key,g in ep.groupby(['color','protocol','offset','plane','target_kind']):
        row=dict(zip(['color','protocol','offset','plane','target_kind'],key,strict=True))
        row.update({k:float(g[k].mean()) for k in metrics})
        v=g.signed_center_mm.dropna().to_numpy();boot=np.mean(v[rng.integers(len(v),size=(5000,len(v)))],axis=1) if len(v) else np.array([np.nan])
        row.update(episodes=len(g),positive_episode_fraction=float(np.mean(v>0)) if len(v) else np.nan,
            ci_low_mm=float(np.quantile(boot,.025)),ci_high_mm=float(np.quantile(boot,.975)))
        summary.append(row)
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    assert sha(ck/'model.safetensors')==manifest['weight_sha256']
    assert all(sha(ck/n)==h for n,h in manifest['processor_sha256'].items())
    write('status.json',dict(complete=True,forecasts=len(plans),unchanged_checkpoint=True,elapsed_seconds=time.monotonic()-started))
    print(pd.DataFrame(summary).query("offset==0 and plane=='table' and target_kind=='same_color'")[['color','protocol','signed_center_mm','ci_low_mm','ci_high_mm','positive_episode_fraction','planar_rmse_mm']].to_string(index=False),flush=True)


if __name__=='__main__':main()
