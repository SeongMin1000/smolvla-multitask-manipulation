#!/usr/bin/env python3
"""Retain per-time/per-joint FM errors for the fixed575 validation experiment.

Exactly reuses previous contexts, explicit noise/time, batch order, precision,
processors and masks. Checkpoints are read-only; no optimization or rollout.
"""

import argparse
import copy
import gc
import hashlib
import json
import logging
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import torch

from evaluate_smolvla_575_validation_loss import (
    PAIR, ROOT, fixed_draw, reduce_losses, prepare_torch_batch,
    load_policy_preserving_checkpoint_dtype, PreTrainedConfig,
    LeRobotDataset, make_pre_post_processors, sha, tensor_fingerprint, write,
)

PRIOR = ROOT/'var/research/575_validation_loss_20261019'
JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--experiment', type=Path, default=PAIR)
    args = p.parse_args()
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', force=True)
    logging.getLogger().addHandler(logging.FileHandler(out/'run.log'))
    torch.set_num_threads(8); torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    contexts = json.loads((PRIOR/'contexts.json').read_text())
    experiment = args.experiment.resolve()
    manifest = json.loads((experiment/'experiment_manifest.json').read_text())
    original_manifest = json.loads((PAIR/'experiment_manifest.json').read_text())
    same_checkpoints = experiment == PAIR.resolve()
    for key in ['parent', 'parent_sha256', 'processor', 'data_root', 'dataset', 'data_revision', 'excluded_episodes']:
        assert manifest[key] == original_manifest[key], key
    old_audits = json.loads((PRIOR/'validation.json').read_text())
    models = {f'{arm}_{step:06d}': experiment/arm/'checkpoints'/f'{step:06d}'/'pretrained_model'
              for arm in ['OFF', 'GLOBAL'] for step in [5000, 10000]}
    write(out/'plan.json', dict(contexts=contexts, joint_order=JOINTS, noise_draws=4,
        models={k:str(v) for k,v in models.items()}, prior=str(PRIOR), experiment=str(experiment),
        training_seed=manifest['seed'], enforce_original_output_parity=same_checkpoints,
        precision='FP32 weights, BF16 autocast, fixed865 processor, batch8; identical previous evaluation.',
        phase_rule='For each locked full-descent segment, assign absolute action frames to three equal-duration bins using min(2, floor(3*(frame-start)/(release-start+1))). Each frame appears once in its bin.',
        release_tail='Retain the previously locked last15 commands ending inclusively at demonstration opening, scored separately for the single release-reaching chunk.',
        aggregation='Valid-action-weighted within physical episode/color, then equal episodes within color and equal colors. Noise draws averaged, not independent trials.',
        scope='FM velocity MSE in normalized joint coordinates, not measured physical position/success. Existing FK forecasts are rescored separately using the same phase masks.',
        limitations=manifest['limitations']))
    shutil.copy2(__file__, out/'evaluation_source.py')
    write(out/'status.json', dict(state='decoding', completed_models=0, total_models=4))
    ds = LeRobotDataset(manifest['dataset'], root=Path(manifest['data_root']), return_uint8=True,
        video_backend='torchcodec', delta_timestamps={'action':[i/30 for i in range(50)]})
    cache = {}
    for i,c in enumerate(contexts):
        if c['index'] not in cache:
            sample = ds[c['index']]
            assert int(sample['episode_index']) == c['episode'] and int(sample['frame_index']) == c['frame']
            assert c['task'] == f'Task{int(sample["task_index"])+1}'
            assert c['episode'] in manifest['excluded_episodes']
            cache[c['index']] = sample
        if (i+1)%500 == 0:
            logging.info('Decoded %d/%d contexts', i+1, len(contexts))
    del ds; gc.collect()
    expanded = [(i,c,draw) for i,c in enumerate(contexts) for draw in range(4)]
    valid = np.stack([~cache[c['index']]['action_is_pad'].numpy() for c in contexts])
    audits = {}; started = time.monotonic()
    for label,path in models.items():
        tick = time.monotonic(); before = sha(path/'model.safetensors')
        if same_checkpoints:
            assert before == old_audits[label]['weight_sha256']
        write(out/'status.json', dict(state='evaluating', model=label, completed_models=len(audits), total_models=4))
        policy = load_policy_preserving_checkpoint_dtype(path, 'cuda').float().eval()
        policy.requires_grad_(False)
        cfg = PreTrainedConfig.from_pretrained(manifest['processor'])
        for key in ['input_features', 'output_features', 'normalization_mapping']:
            setattr(policy.config, key, copy.deepcopy(getattr(cfg, key)))
        processor, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=manifest['processor'])
        assert policy.config.action_feature.shape == (6,) and not policy.config.adapt_to_pi_aloha
        errors = np.full((len(contexts),4,50,6), np.nan, dtype=np.float32)
        scalars = []; digest = hashlib.blake2b(digest_size=16)
        for first in range(0,len(expanded),8):
            chunk = expanded[first:first+8]
            batch = prepare_torch_batch([cache[c['index']] for _,c,_ in chunk], processor, torch.device('cuda'))
            draws = [fixed_draw(c['index'],draw) for _,c,draw in chunk]
            noise = torch.stack([v[0] for v in draws]).cuda(); times = torch.stack([v[1] for v in draws]).cuda()
            focus = torch.zeros(len(chunk),50,dtype=torch.bool,device='cuda')
            for j,(_,c,_) in enumerate(chunk):
                focus[j,c['focus_start']:c['focus_end']] = True
            digest.update(tensor_fingerprint([batch[k] for k in sorted(batch) if isinstance(batch[k],torch.Tensor)] + [noise,times]).encode())
            with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
                images,masks = policy.prepare_images(batch)
                raw = policy.model(images,masks,batch['observation.language.tokens'],
                    batch['observation.language.attention_mask'],policy.prepare_state(batch),
                    policy.prepare_action(batch),noise=noise,time=times)
                full,focused,_,_ = reduce_losses(raw,~batch['action_is_pad'],focus)
                if first == 0:
                    native,_ = policy(batch,noise=noise,time=times,reduction='none')
                    native_error = float((native-full).abs().max())
                    assert native_error == 0
            current = raw[:,:,:6].float().cpu().numpy()
            assert np.isfinite(current).all() and (current >= 0).all()
            for (context,_,draw),sample in zip(chunk,current,strict=True):
                errors[context,draw] = sample
            scalars.extend(np.stack([full.float().cpu().numpy(),focused.float().cpu().numpy()],1))
            if (first//8+1)%100 == 0:
                logging.info('%s %d/%d batches',label,first//8+1,(len(expanded)+7)//8)
        scalar_array = np.asarray(scalars)
        discrepancy = None
        if same_checkpoints:
            previous = pd.read_csv(PRIOR/(label+'_samples.csv')).sort_values(['context','noise_draw'])
            discrepancy = float(np.max(np.abs(scalar_array-previous[['fm_loss','focused_fm_loss']].to_numpy())))
            assert discrepancy < 1e-7, discrepancy
        assert np.isfinite(errors).all()
        assert digest.hexdigest() == old_audits[label]['input_fingerprint']
        assert before == sha(path/'model.safetensors')
        np.savez_compressed(out/(label+'_losses.npz'), losses=errors, valid=valid,
                            scalar_full=scalar_array[:,0].reshape(len(contexts),4),
                            scalar_focused=scalar_array[:,1].reshape(len(contexts),4))
        audits[label] = dict(weight_sha256=before, unchanged=True, input_fingerprint=digest.hexdigest(),
            native_forward_max_abs=native_error, previous_scalar_max_abs=discrepancy,
            loss_shape=list(errors.shape), seconds=time.monotonic()-tick)
        write(out/'validation.json',audits)
        logging.info('%s complete: prior scalar discrepancy %s, %.1fs',label,discrepancy,time.monotonic()-tick)
        del policy,processor,post,batch,raw,images,masks,noise,times,errors
        gc.collect(); torch.cuda.empty_cache()
    write(out/'status.json',dict(state='complete',completed_models=4,total_models=4,
        seconds=time.monotonic()-started,contexts=len(contexts)))
    (out/'COMPLETE').write_text('Per-time/per-axis fixed validation losses complete. No training or physical execution.\n')


if __name__ == '__main__':
    main()
