#!/usr/bin/env python3
"""Read-only PCGrad mechanism audit; replay an ON checkpoint in memory only.

Compares projected/unprojected one-step AdamW updates from the SAME model and
optimizer state. This is a counterfactual along the ON path, not a second run.
No training checkpoint is written or modified.
"""
import argparse
import collections
import gc
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'train'))

from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from train_smolvla_same_color_pcgrad import (
    SameColorBalancedSampler, TASK1_EPISODE_RANGES, TASK2_EPISODE_RANGES,
    compute_accumulated_task_gradient, compute_pcgrad, load_model_exact_stats,
    build_optimizer_and_scheduler, resolve_local_path,
)
from lerobot.common.train_utils import load_training_state
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.transforms.transforms import ImageTransforms, ImageTransformsConfig
from lerobot.utils.random_utils import get_rng_state, set_rng_state


def distribution(values):
    values = np.asarray(values)
    return dict(zip(['min', 'p25', 'median', 'p75', 'p95', 'max'],
                    np.quantile(values, [0, .25, .5, .75, .95, 1]).tolist()))


def log_geometry(experiment, out):
    data = pd.read_csv(experiment / 'ON/training_metrics.csv')
    a, b, c = [data[k].to_numpy() for k in ['g1_norm', 'g2_norm', 'cosine']]
    conflict = data.projection_applied.to_numpy().astype(bool)
    x, y = a+b*c, b*np.sqrt(np.maximum(0, 1-c*c))
    u, v = np.where(conflict, 1-c*b/a, 1), np.where(conflict, 1-c*a/b, 1)
    xx, yy = u*a+v*b*c, v*y
    angles = np.degrees(np.arctan2(np.abs(x*yy-y*xx), x*xx+y*yy))
    data['aggregate_rotation_deg_approx'] = angles
    data['aggregate_norm_ratio_approx'] = np.hypot(xx, yy)/np.hypot(x, y)
    data.to_csv(out / 'reconstructed_gradient_geometry.csv', index=False)
    result = dict(steps=len(data), projection_count=int(conflict.sum()),
                  projection_fraction=float(conflict.mean()),
                  negative_cosine=distribution(c[conflict]),
                  rotation_conflicts_deg=distribution(angles[conflict]),
                  rotation_all_steps_mean_deg=float(angles.mean()),
                  all_steps_rotation_below_1deg_fraction=float((angles < 1).mean()),
                  projected_steps_rotation_below_5deg_fraction=float((angles[conflict] < 5).mean()),
                  aggregate_norm_ratio_conflicts=distribution(data.loc[conflict, 'aggregate_norm_ratio_approx']),
                  clipping_threshold=10, clipping_count=int((data.final_grad_norm > 10).sum()),
                  limitation='Approximate reconstruction from rounded logged norms/cosines; pre-Adam geometry only.')
    (out / 'log_geometry_summary.json').write_text(json.dumps(result, indent=2))
    return data, result


@torch.no_grad()
def adam_update(parameter, gradient, state, group):
    """FP32 parameter increment, including rounding, from the saved Adam state."""
    beta1, beta2 = group['betas']
    step = int(state['step'].item()) + 1
    m = state['exp_avg'].clone().lerp_(gradient, 1-beta1)
    v = state['exp_avg_sq'].clone().mul_(beta2).addcmul_(gradient, gradient, value=1-beta2)
    denominator = v.sqrt().div_(math.sqrt(1-beta2**step)).add_(group['eps'])
    after = parameter.detach().clone().mul_(1-group['lr']*group['weight_decay'])
    after.addcdiv_(m, denominator, value=-group['lr']/(1-beta1**step))
    return after - parameter.detach()


def vector_metrics(sums):
    aa, bb, ab, dd, count, sign = [float(v) for v in torch.stack(sums).cpu()]
    cos = float(np.clip(ab/max(math.sqrt(aa*bb), 1e-300), -1, 1))
    return dict(angle_degrees=math.degrees(math.acos(cos)),
                relative_l2_difference=math.sqrt(max(dd, 0)/max(aa, 1e-300)),
                norm_ratio=math.sqrt(bb/max(aa, 1e-300)), sign_difference_fraction=sign/max(count, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--checkpoint-step', type=int, default=7500)
    parser.add_argument('--replay-steps', type=int, default=10)
    parser.add_argument('--phase-gradients', action='store_true')
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    torch.set_num_threads(8)
    (out / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    data, geometry = log_geometry(args.experiment, out)
    roots = [resolve_local_path('eslab1234/' + n) for n in [
        'smolvla_task1_hil_575_285k_v4_120ep_trimmed_merged',
        'smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged']]
    tf = ImageTransforms(ImageTransformsConfig(enable=True, max_num_transforms=3, random_order=False))
    datasets = [LeRobotDataset('eslab1234/' + p.name, root=p, image_transforms=tf,
                              delta_timestamps={'action': [i/30 for i in range(50)]}, return_uint8=True)
                for p in roots]
    phase_releases = []
    if args.phase_gradients:
        for file in ['task1_retention_v1_20261016/segments.csv', 'evaluation/segments.csv']:
            segment = pd.read_csv(args.experiment/file)
            phase_releases.append(segment[segment.source == 'branch'].set_index('episode').release_frame.to_dict())
    sampler = SameColorBalancedSampler(roots[0]/'meta/episodes/chunk-000/file-000.parquet',
        roots[1]/'meta/episodes/chunk-000/file-000.parquet', TASK1_EPISODE_RANGES, TASK2_EPISODE_RANGES, 16, 42)
    for _ in range(args.checkpoint_step):
        sampler.sample_step()
    checkpoint = args.experiment / f'ON/checkpoints/{args.checkpoint_step:06d}'
    policy = load_policy_preserving_checkpoint_dtype(checkpoint/'pretrained_model', 'cuda').train()
    named = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    assert len(params) == 153 and all(p.dtype == torch.float32 for p in params)
    stats = load_model_exact_stats(str(checkpoint/'pretrained_model'), logging.getLogger('audit'))
    preprocessor, _ = make_pre_post_processors(policy_cfg=policy.config, dataset_stats=stats)
    optimizer, scheduler = build_optimizer_and_scheduler(params, 2e-6, 1e-6, 300, 15000)
    beta_dist = torch.distributions.Beta(concentration1=1.5, concentration0=1.0)
    loaded_step, optimizer, scheduler = load_training_state(checkpoint, optimizer, scheduler)
    assert loaded_step == args.checkpoint_step
    group = optimizer.param_groups[0]
    rows, layer_rows, replay, phase_rows = [], [], [], []
    for step in range(loaded_step+1, loaded_step+args.replay_steps+1):
        color, idx1, idx2 = sampler.sample_step()
        raw1, raw2 = [datasets[0][i] for i in idx1], [datasets[1][i] for i in idx2]
        times = beta_dist.sample((16,)).cuda().float()*.999+.001
        noise = torch.randn((16, 50, 32), device='cuda', dtype=torch.float32)
        gradients, losses, before_gradient_rng = [], [], []
        for raw in [raw1, raw2]:
            before_gradient_rng.append(get_rng_state())
            g, loss = compute_accumulated_task_gradient(policy, params, raw, preprocessor, noise, times,
                8, torch.device('cuda'), valid_frame_accumulation=True)
            gradients.append(g)
            losses.append(loss)
        g1, g2 = gradients
        p1, p2, dot, cosine, conflict = compute_pcgrad(g1, g2)
        near_gradients, near_losses, near_fractions = [], [], []
        if args.phase_gradients:
            after_rng = get_rng_state()
            for task, raw in enumerate([raw1, raw2]):
                masked, n_before, n_near = [], 0, 0
                for sample in raw:
                    release = phase_releases[task].get(int(sample['episode_index']), np.nan)
                    frame = int(sample['frame_index'])
                    indices = torch.arange(50) + frame
                    outside = (indices < release-14) | (indices > release) if np.isfinite(release) else torch.ones(50, dtype=torch.bool)
                    original_pad = sample.get('action_is_pad', torch.zeros(50, dtype=torch.bool))
                    new_pad = original_pad | outside.to(original_pad.device)
                    masked.append(dict(sample, action_is_pad=new_pad))
                    n_before += int((~original_pad).sum())
                    n_near += int((~new_pad).sum())
                assert n_near > 0
                set_rng_state(before_gradient_rng[task])
                g, loss = compute_accumulated_task_gradient(policy, params, masked, preprocessor, noise, times,
                    8, torch.device('cuda'), valid_frame_accumulation=True)
                near_gradients.append(g)
                near_losses.append(loss)
                near_fractions.append(n_near/n_before)
            set_rng_state(after_rng)
        near_sums = [torch.zeros((), device='cuda', dtype=torch.float64) for _ in range(7)]
        sums = [torch.zeros((), device='cuda', dtype=torch.float64) for _ in range(6)]
        grad_sums = [v.clone() for v in sums]
        layers = collections.defaultdict(lambda: [torch.zeros((), device='cuda', dtype=torch.float64) for _ in range(3)])
        q_before = q_expected = q_param = None
        for parameter_index, ((name, parameter), a, b, pa, pb) in enumerate(zip(named, g1, g2, p1, p2, strict=True)):
            raw, projected = .5*(a+b), .5*(pa+pb)
            # Historical norms are <10; ensure the live replay also needs no clipping.
            gr = [raw.square().sum(dtype=torch.float64), projected.square().sum(dtype=torch.float64),
                  (raw*projected).sum(dtype=torch.float64), (raw-projected).square().sum(dtype=torch.float64),
                  torch.tensor(raw.numel(), device='cuda', dtype=torch.float64), (raw.sign()!=projected.sign()).sum(dtype=torch.float64)]
            grad_sums = [u+v for u, v in zip(grad_sums, gr, strict=True)]
            off_delta = adam_update(parameter, raw, optimizer.state[parameter], group)
            on_delta = adam_update(parameter, projected, optimizer.state[parameter], group)
            if args.phase_gradients:
                n1, n2 = near_gradients[0][parameter_index], near_gradients[1][parameter_index]
                ns = [n1.square().sum(dtype=torch.float64), n2.square().sum(dtype=torch.float64),
                      (n1*n2).sum(dtype=torch.float64), (n1*off_delta).sum(dtype=torch.float64),
                      (n1*on_delta).sum(dtype=torch.float64), (n2*off_delta).sum(dtype=torch.float64),
                      (n2*on_delta).sum(dtype=torch.float64)]
                near_sums = [u+v for u, v in zip(near_sums, ns, strict=True)]
            ds = [off_delta.square().sum(dtype=torch.float64), on_delta.square().sum(dtype=torch.float64),
                  (off_delta*on_delta).sum(dtype=torch.float64), (off_delta-on_delta).square().sum(dtype=torch.float64),
                  torch.tensor(off_delta.numel(), device='cuda', dtype=torch.float64),
                  (off_delta.sign()!=on_delta.sign()).sum(dtype=torch.float64)]
            sums = [u+v for u, v in zip(sums, ds, strict=True)]
            layer = 'expert_layer_' + name.split('lm_expert.layers.')[1].split('.')[0] if 'lm_expert.layers.' in name else name.rsplit('.', 1)[0]
            ds = [a.square().sum(dtype=torch.float64), b.square().sum(dtype=torch.float64), (a*b).sum(dtype=torch.float64)]
            layers[layer] = [u+v for u, v in zip(layers[layer], ds, strict=True)]
            parameter.grad = projected
            if name.endswith('lm_expert.layers.0.self_attn.q_proj.weight'):
                q_before, q_expected, q_param = parameter.detach().clone(), on_delta, parameter
        gradient_norm = math.sqrt(float(grad_sums[1]))
        assert gradient_norm < 10
        gradient_metric, update_metric = vector_metrics(grad_sums), vector_metrics(sums)
        expected = data[data.step == step].iloc[0]
        check = dict(step=step, color=color, expected_color=expected.color,
                     loss_t1=losses[0], loss_t2=losses[1], expected_loss_t1=expected.loss_t1,
                     expected_loss_t2=expected.loss_t2, cosine=cosine, expected_cosine=expected.cosine,
                     matches_rounded_log=bool(color==expected.color and abs(losses[0]-expected.loss_t1)<1e-5
                                              and abs(losses[1]-expected.loss_t2)<1e-5 and abs(cosine-expected.cosine)<1e-4))
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        actual = q_param.detach()-q_before
        check['query_matrix_update_formula_max_abs_error'] = float((actual-q_expected).abs().max())
        replay.append(check)
        if args.phase_gradients:
            n1sq, n2sq, ndot, n1off, n1on, n2off, n2on = [float(v) for v in torch.stack(near_sums).cpu()]
            phase_rows.append(dict(step=step, color=color, global_cosine=cosine, global_conflict=conflict,
                near_release_cosine=ndot/max(math.sqrt(n1sq*n2sq), 1e-300), near_release_conflict=ndot < 0,
                near_target_fraction_t1=near_fractions[0], near_target_fraction_t2=near_fractions[1],
                near_loss_t1=near_losses[0], near_loss_t2=near_losses[1],
                first_order_near_loss_t1_change_off=n1off, first_order_near_loss_t1_change_on=n1on,
                first_order_near_loss_t2_change_off=n2off, first_order_near_loss_t2_change_on=n2on))
            pd.DataFrame(phase_rows).to_csv(out/'near_release_gradient_probe.csv', index=False)
        row = dict(step=step, color=color, conflict=conflict, cosine=cosine,
                   **{'gradient_'+k: v for k, v in gradient_metric.items()},
                   **{'adam_parameter_update_'+k: v for k, v in update_metric.items()})
        rows.append(row)
        for name, sums3 in layers.items():
            a2, b2, ab = [float(v) for v in torch.stack(sums3).cpu()]
            layer_rows.append(dict(step=step, color=color, global_conflict=conflict, layer=name,
                                   cosine=ab/max(math.sqrt(a2*b2), 1e-300), g1_norm=math.sqrt(a2), g2_norm=math.sqrt(b2)))
        logging.info('step=%d matches_log=%s conflict=%s gradient_angle=%.4f Adam_update_angle=%.4f',
                     step, check['matches_rounded_log'], conflict, gradient_metric['angle_degrees'], update_metric['angle_degrees'])
        pd.DataFrame(rows).to_csv(out/'same_state_update_comparison.csv', index=False)
        pd.DataFrame(layer_rows).to_csv(out/'layer_gradients.csv', index=False)
        (out/'replay_validation.json').write_text(json.dumps(replay, indent=2))
        del gradients, g1, g2, p1, p2, raw1, raw2, noise, times, q_before, q_expected, actual
        del near_gradients, before_gradient_rng
        gc.collect()
    frame = pd.DataFrame(rows)
    negative = frame[frame.conflict]
    report = dict(checkpoint_step=loaded_step, replay_steps=len(frame),
                  replay_matches_original_rounded_logs=all(r['matches_rounded_log'] for r in replay),
                  actual_query_update_formula_max_abs_error=max(r['query_matrix_update_formula_max_abs_error'] for r in replay),
                  conflict_probe_count=len(negative),
                  gradient_angle_conflicts=distribution(negative.gradient_angle_degrees),
                  adam_update_angle_conflicts=distribution(negative.adam_parameter_update_angle_degrees),
                  adam_update_relative_difference_conflicts=distribution(negative.adam_parameter_update_relative_l2_difference),
                  note='Ten sequential steps replayed on an in-memory ON-path copy. Counterfactual OFF update uses the same current ON weights/moments, not the independently trained OFF trajectory. This is a local mechanism diagnostic, not a generalization or performance test.')
    (out/'live_probe_summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
