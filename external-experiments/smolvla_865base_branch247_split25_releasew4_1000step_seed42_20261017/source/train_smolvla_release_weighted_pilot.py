#!/usr/bin/env python3
"""One-variable release-window weighting on the frozen matched OFF trainer.

Runs the immutable 865 pilot trainer, replacing only its task loss reduction.
No PCGrad, replay, sampler, model, augmentation, optimizer or LR changes.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


def release_weights(frame, horizon, release, factor, before=14, after=2):
    if factor < 1:
        raise ValueError('Release weight must be >=1')
    frames = frame+np.arange(horizon)
    selected = np.zeros(horizon,bool) if release is None else (
        (frames >= release-before)&(frames <= release+after))
    return np.where(selected,factor,1.).astype(np.float32)


def weighted_loss_sum(losses, weights, valid):
    """Unreduced per-joint FM loss with episode padding excluded."""
    masked = weights*valid.to(weights.dtype)
    return (losses*masked.unsqueeze(-1)).sum(), masked.sum()*losses.shape[-1]


def make_gradient(base, annotations, factor, diagnostics):
    def gradient(policy, params, raw, preprocessor, noise, times, microbatch, device,
                 valid_frame_accumulation=False):
        assert valid_frame_accumulation
        if factor == 1:
            return base.compute_accumulated_task_gradient_original(
                policy,params,raw,preprocessor,noise,times,microbatch,device,True)
        weights = []
        valid = []
        for sample in raw:
            # Dataset-local global indices overlap between Task1 and Task2;
            # resolve by exact dataset task text, never by color or image.
            text = sample['task']
            if isinstance(text,list):
                assert len(text)==1; text=text[0]
            if 'place each block separately' in text: task='Task1'
            elif 'stack each block' in text: task='Task2'
            else: raise ValueError(f'Unknown task text:{text}')
            release = annotations['episodes'][task][str(int(sample['episode_index']))]['release_frame']
            horizon = sample['action'].shape[0]
            weights.append(release_weights(int(sample['frame_index']),horizon,release,factor))
            valid.append(~sample['action_is_pad'])
        weights = torch.as_tensor(np.stack(weights),device=device)
        valid = torch.stack(valid).to(device)
        total_mass = (weights*valid).sum()
        assert float(total_mass)>0
        # Same task mean as OFF, with normalized temporal weights. Total task
        # mass is accumulated before splitting into microbatches.
        accum = None; logged_loss=0.
        for start in range(0,len(raw),microbatch):
            stop = min(start+microbatch,len(raw))
            batch = base.prepare_torch_batch(raw[start:stop],preprocessor,device)
            assert not policy.config.adapt_to_pi_aloha
            policy.zero_grad(set_to_none=True)
            images,img_masks = policy.prepare_images(batch)
            state = policy.prepare_state(batch)
            actions = policy.prepare_action(batch)
            losses = policy.model.forward(images,img_masks,batch['observation.language.tokens'],
                batch['observation.language.attention_mask'],state,actions,noise[start:stop],times[start:stop])
            losses = losses[:,:,:policy.config.action_feature.shape[0]]
            # Exact same six action dimensions and valid padding mask as OFF.
            assert losses.shape[-1]==6 and losses.shape[:2]==weights[start:stop].shape
            numerator,_ = weighted_loss_sum(losses,weights[start:stop],valid[start:stop])
            loss = numerator/(total_mass*losses.shape[-1])
            grads = torch.autograd.grad(loss,params,retain_graph=False,create_graph=False)
            logged_loss += float(loss.detach())
            if accum is None: accum=[g.detach().clone() for g in grads]
            else:
                for current,g in zip(accum,grads,strict=True):current.add_(g.detach())
            del batch,images,img_masks,state,actions,losses,numerator,loss,grads
        selected = weights>1
        diagnostics['calls'] += 1
        diagnostics['valid_frames'] += int(valid.sum())
        diagnostics['selected_valid_frames'] += int((selected&valid).sum())
        diagnostics['weighted_mass'] += float(total_mass)
        policy.zero_grad(set_to_none=True)
        return accum,logged_loss
    return gradient


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--frozen-source',type=Path,required=True)
    parser.add_argument('--release-annotations',type=Path,required=True)
    parser.add_argument('--release-weight',type=float,required=True)
    args,remaining=parser.parse_known_args()
    sys.path.insert(0,str(args.frozen_source))
    import train_smolvla_pcgrad_pilot as base
    from train_smolvla_same_color_pcgrad import prepare_torch_batch
    base.prepare_torch_batch=prepare_torch_batch
    base.compute_accumulated_task_gradient_original=base.compute_accumulated_task_gradient
    annotations=json.loads(args.release_annotations.read_text())
    diagnostics=dict(calls=0,valid_frames=0,selected_valid_frames=0,weighted_mass=0.)
    base.compute_accumulated_task_gradient=make_gradient(base,annotations,args.release_weight,diagnostics)
    assert remaining[remaining.index('--mode')+1]=='OFF'
    output=Path(remaining[remaining.index('--output-dir')+1])
    sys.argv=[str(args.frozen_source/'train_smolvla_pcgrad_pilot.py')]+remaining
    base.main()
    diagnostics.update(release_weight=args.release_weight,pre_open_frames=14,post_open_frames=2,
        normalization='Per-task weighted valid action-frame mean; equal0.5 task weights; all6 action dimensions.',
        inherited_trainer_source=str(args.frozen_source/'train_smolvla_pcgrad_pilot.py'))
    (output/'release_weight_diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    actual=json.loads((output/'actual_training_args.json').read_text())
    actual.update(release_weight=args.release_weight,release_annotations=str(args.release_annotations),
                  release_weight_normalization=diagnostics['normalization'])
    (output/'actual_training_args.json').write_text(json.dumps(actual,indent=2)+'\n')
    for checkpoint in sorted((output/'checkpoints').glob('*/pretrained_model')):
        if checkpoint.parent.name=='last':continue
        (checkpoint/'release_weight_diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
        (checkpoint/'actual_training_args.json').write_text(json.dumps(actual,indent=2)+'\n')


if __name__=='__main__':main()
