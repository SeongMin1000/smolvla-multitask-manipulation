#!/usr/bin/env python3
"""Refresh the recorded observation five frames before GT opening.

Complementary to the original long forecast: scores first six commands through
GT opening and checks opening in up to eight commands. No simulated rollout.
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(1, str(Path(__file__).resolve().parents[1]/'train'))
from train_smolvla_pcgrad_pilot import configure_policy
from analyze_smolvla_pcgrad_pilot_retention import bootstrap_delta
from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_gradient_conflict import prepare_torch_batch
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from evaluate_smolvla_pcgrad_learning_curve import build_reused_plan
from evaluate_smolvla_task1_retention import score
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir; out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8); torch.manual_seed(42)
    source = json.loads((args.experiment/'evaluation/manifest.json').read_text())
    _, roots, identifiers, parts, _ = build_reused_plan(args.reference_root)
    experiment = json.loads((args.experiment/'experiment_manifest.json').read_text())
    geometry = json.loads((args.reference_root/'direction_evaluation/validation.json').read_text())
    fk = URDFFK(geometry['urdf']); validation = fk.validate()
    normal = np.array(geometry['table_plane_normal']); plane = np.eye(3)-np.outer(normal,normal)
    slots_raw = pd.read_csv(args.reference_root/'direction_evaluation/task1_slot_references.csv')
    slots = {(r.source,r.color):np.array([r.x_m,r.y_m,r.z_m])
             for r in slots_raw.itertuples() if r.tcp_local_z_offset_m == 0}
    plan = []
    for p in source['plan']:
        p = p.copy(); release = p['frame']+p['release_offset']; p['original_frame'] = p['frame']
        p['frame'] = release-5; p['release_offset'] = 5
        part = parts[p['task'],p['source']][p['episode']]
        p['index'] = int(part.iloc[p['frame']]['index']); p['horizon'] = min(8,len(part)-p['frame'])
        assert p['horizon'] >= 6
        plan.append(p)
    (out/'manifest.json').write_text(json.dumps(dict(plan=plan,protocol=__doc__,base=experiment['base']),indent=2)+'\n')
    datasets = {k:LeRobotDataset(identifiers[k],root=r,return_uint8=True) for k,r in roots.items()}
    cache = {}
    for p in plan:
        key = p['task'],p['source'],p['index']
        if key not in cache:
            cache[key] = datasets[key[:2]][p['index']]
    specs = [('BASE',0,Path(experiment['base']))]+[
        (arm,1000,args.experiment/arm/'checkpoints/001000/pretrained_model') for arm in ['OFF','GLOBAL','MODULE']]
    rows = []; identities = {}
    for arm, step, path in specs:
        label = f'{arm}_{step:06d}'; print(f'Inferring refreshed observations: {label}',flush=True)
        identities[label] = dict(path=str(path),sha256=hashlib.sha256((path/'model.safetensors').read_bytes()).hexdigest())
        for name in ['policy_preprocessor_step_5_normalizer_processor.safetensors',
                     'policy_postprocessor_step_0_unnormalizer_processor.safetensors']:
            assert (path/name).read_bytes() == (Path(experiment['base'])/name).read_bytes()
        policy = load_policy_preserving_checkpoint_dtype(path,'cuda'); configure_policy(policy); policy.eval()
        processor, postprocessor = make_pre_post_processors(policy_cfg=policy.config,pretrained_path=path)
        predictions = np.empty((len(plan),50,6),np.float32)
        for begin in range(0,len(plan),32):
            current = plan[begin:begin+32]
            batch = prepare_torch_batch([cache[p['task'],p['source'],p['index']] for p in current],processor,torch.device('cuda'))
            batch.pop('action',None)
            noise = torch.stack([torch.randn(50,32,generator=torch.Generator().manual_seed(p['seed'])) for p in current]).cuda()
            policy.reset()
            with torch.inference_mode():
                predictions[begin:begin+len(current)] = postprocessor(policy.predict_action_chunk(batch,noise=noise)).cpu().numpy()
        assert np.isfinite(predictions).all()
        np.save(out/f'{label}_actions.npy',predictions)
        for i, (pred,p) in enumerate(zip(predictions,plan,strict=True)):
            h = p['horizon']; frame = p['frame']
            ref = np.stack(parts[p['task'],p['source']][p['episode']].action.iloc[frame:frame+h])
            metrics = score(pred[:h],ref,fk,plane,frame,5)
            metrics.update(gt_contains_open=float((ref[:,5] >= 35).any()),
                           release_gripper_error=float(pred[5,5]-ref[5,5]),
                           contains_open_25=float((pred[:h,5] >= 25).any()),
                           contains_open_30=float((pred[:h,5] >= 30).any()),
                           scored_frames=6, opening_window_frames=h,
                           signed_toward_slot_mm=np.nan)
            if p['task'] == 'T2':
                axis = plane @ (slots[p['source'],p['color']]-fk.points(ref[5]))
                if np.linalg.norm(axis) > .005:
                    axis /= np.linalg.norm(axis)
                    metrics['signed_toward_slot_mm'] = float(((fk.points(pred[:6])-fk.points(ref[:6])) @ plane @ axis).mean()*1000)
            rows.append(dict(arm=arm,step=step,context_id=i,
                **{k:p[k] for k in ['task','source','pilot_split','segment_id','episode','color','repeat']},**metrics))
        del policy,processor,postprocessor,batch,noise; gc.collect(); torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(out/'forecast_scores.csv',index=False)
    frame = pd.DataFrame(rows)
    keys = ['arm','step','task','source','pilot_split','segment_id','episode','color']
    metrics = [c for c in frame if c not in keys+['context_id','repeat']]
    segments = frame.groupby(keys,as_index=False)[metrics].mean()
    assert len(segments) == 441*4
    segments.to_csv(out/'segment_scores.csv',index=False)
    colors = segments.groupby(keys[:5]+['color'],as_index=False)[metrics].mean()
    colors.to_csv(out/'summary_by_color.csv',index=False)
    macro = colors.groupby(keys[:5],as_index=False)[metrics].mean()
    macro.to_csv(out/'summary_color_macro.csv',index=False)
    paired = []; rng = np.random.default_rng(20261017)
    for candidate,reference in [('OFF','BASE'),('GLOBAL','OFF'),('MODULE','OFF')]:
        both = segments[segments.arm == candidate].merge(segments[segments.arm == reference],
            on=keys[2:],suffixes=('_new','_ref'),validate='one_to_one')
        for group, part in both.groupby(['task','source','pilot_split']):
            for metric in ['planar_rmse_mm','over10','over20','contains_open','gripper_mae','release_gripper_error']:
                delta = part[['episode','color']].copy(); delta[metric] = part[metric+'_new']-part[metric+'_ref']
                mean,low,high = bootstrap_delta(delta,metric,rng)
                paired.append(dict(candidate=candidate,reference=reference,
                    **dict(zip(['task','source','pilot_split'],group,strict=True)),metric=metric,
                    delta=mean,ci_low=low,ci_high=high))
    pd.DataFrame(paired).to_csv(out/'paired_comparisons.csv',index=False)
    validation.update(models=4,forecasts=len(frame),GT_contains_open_all=bool(frame.gt_contains_open.eq(1).all()),
        prior_trajectory_anchors_replaced_with_GT_release_minus5=True,matching_noise_seeds=True,
        processor_artifacts_match_parent=True,checkpoint_identities=identities,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitations=['Recorded observations and command FK only; no physical or closed-loop outcomes.',
            'Refreshed input depends on demonstration GT release timing; this is a diagnostic, not a deployable timing oracle.',
            'Opening is evaluated in only6-8 commands; absence is censored.',
            'Pilot holdout may overlap parent training; one seed, selected Clean cohort, exploratory intervals.'])
    (out/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    (out/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    (out/'COMPLETE').write_text('Four models evaluated with refreshed recorded observations.\n')
    print(macro[keys[:5]+['planar_rmse_mm','over10','contains_open','gt_contains_open','release_gripper_error']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
