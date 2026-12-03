#!/usr/bin/env python3
"""Read-only global/module PCGrad one-step screening on recorded observations.

Each condition starts from the same original checkpoint and fresh AdamW state.
All three candidate updates use identical task gradients. Generated action
chunks are scored on episodes disjoint from that condition's update batch.
These are training-domain diagnostics, never robot rollouts or held-out tests.
"""

import argparse
import gc
import json
import logging
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'train'))
from smolvla_module_pcgrad import compute_module_pcgrad, parameter_module_groups
from train_smolvla_same_color_pcgrad import compute_accumulated_task_gradient, compute_pcgrad
from diagnose_smolvla_full_descent import fm_randomness, digest
from analyze_smolvla_gradient_conflict import extract_parameter_groups, prepare_torch_batch
from analyze_smolvla_transport_direction import COLORS, table
from analyze_smolvla_descent_slot_direction import URDFFK
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from evaluate_smolvla_task1_retention import score
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors


METRICS = ['planar_rmse_mm', 'arm_rmse_deg', 'gripper_mae', 'signed_toward_slot_mm',
           'along_slot_mae_mm', 'positive_slot_error_mm', 'contains_open', 'sustained_open']


def write(path, obj):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj, indent=2)); temporary.replace(path)


def angle_and_difference(left, right):
    aa = bb = ab = dd = 0.
    for a, b in zip(left, right, strict=True):
        aa += float(a.square().sum(dtype=torch.float64)); bb += float(b.square().sum(dtype=torch.float64))
        ab += float((a*b).sum(dtype=torch.float64)); dd += float((a-b).square().sum(dtype=torch.float64))
    cosine = np.clip(ab/max(math.sqrt(aa*bb), 1e-300), -1, 1)
    return math.degrees(math.acos(cosine)), math.sqrt(dd/max(aa, 1e-300))


def action_scores(predictions, contexts, parts, fk, plane, slots):
    rows = []
    for pred, c in zip(predictions, contexts, strict=True):
        a = np.stack(parts[c['task']][c['episode']].action)
        frame, h, offset = c['frame'], c['horizon'], c['release_offset']
        ref = a[frame:frame+h]
        metrics = score(pred[:h], ref, fk, plane, frame, offset)
        metrics.update(signed_toward_slot_mm=np.nan, along_slot_mae_mm=np.nan,
                       positive_slot_error_mm=np.nan, direction_identifiable=False)
        if c['task'] == 'Task2':
            axis = plane @ (slots[c['color']]-fk.points(ref[offset]))
            if np.linalg.norm(axis) > .005:
                axis /= np.linalg.norm(axis)
                near = ((fk.points(pred[:h])-fk.points(ref)) @ plane*1000)[offset-14:offset+1]
                signed = near @ axis
                metrics.update(signed_toward_slot_mm=float(signed.mean()),
                               along_slot_mae_mm=float(np.abs(signed).mean()),
                               positive_slot_error_mm=float(np.maximum(signed, 0).mean()),
                               direction_identifiable=True)
        rows.append(dict(task=c['task'], episode=c['episode'], color=c['color'],
                         noise_draw=c['noise_draw'], **metrics))
    return pd.DataFrame(rows)


def summarize(out, rows, cases):
    raw = pd.DataFrame(rows); raw.to_csv(out/'forecast_scores.csv', index=False)
    keys = ['model', 'condition', 'color', 'phase', 'repeat', 'candidate', 'task', 'episode']
    episodes = raw.groupby(keys, as_index=False)[METRICS].mean()
    episodes.to_csv(out/'episode_scores.csv', index=False)
    condition = episodes.groupby(keys[:-1], as_index=False)[METRICS].mean()
    condition.to_csv(out/'condition_scores.csv', index=False)
    bycolor = condition.groupby(['model', 'candidate', 'task', 'color'], as_index=False)[METRICS].mean()
    bycolor.to_csv(out/'summary_by_color.csv', index=False)
    macro = bycolor.groupby(['model', 'candidate', 'task'], as_index=False)[METRICS].mean()
    macro.to_csv(out/'summary_macro.csv', index=False)
    deltas = []
    for candidate, reference in [('MODULE', 'OFF'), ('GLOBAL', 'OFF'), ('MODULE', 'GLOBAL'),
                                 ('OFF', 'BEFORE'), ('GLOBAL', 'BEFORE'), ('MODULE', 'BEFORE')]:
        pair = condition[condition.candidate == candidate].merge(condition[condition.candidate == reference],
            on=['model', 'condition', 'color', 'phase', 'repeat', 'task'], suffixes=('_new', '_ref'), validate='one_to_one')
        for _, r in pair.iterrows():
            deltas.append(dict(model=r.model, condition=r.condition, color=r.color, phase=r.phase,
                               repeat=r['repeat'], task=r.task, candidate=candidate, reference=reference,
                               **{m: r[m+'_new']-r[m+'_ref'] for m in METRICS}))
    delta = pd.DataFrame(deltas); delta.to_csv(out/'paired_condition_changes.csv', index=False)
    color_delta = delta.groupby(['model', 'candidate', 'reference', 'task', 'color'], as_index=False)[METRICS].mean()
    color_delta.to_csv(out/'paired_changes_by_color.csv', index=False)
    color_delta.groupby(['model', 'candidate', 'reference', 'task'], as_index=False)[METRICS].mean().to_csv(out/'paired_macro_changes.csv', index=False)
    # Counts describe these fixed conditions; overlapping episodes/three phases are not independent trials.
    counts = []
    for (model, candidate, reference), g in delta.groupby(['model', 'candidate', 'reference']):
        t1 = g[g.task == 'Task1'].set_index('condition')
        t2 = g[g.task == 'Task2'].set_index('condition')
        counts.append(dict(model=model, candidate=candidate, reference=reference, conditions=len(t1),
            Task2_planar_better=int((t2.planar_rmse_mm < 0).sum()),
            Task1_planar_better=int((t1.planar_rmse_mm < 0).sum()),
            both_planar_better=int(((t1.planar_rmse_mm < 0) & (t2.planar_rmse_mm < 0)).sum()),
            Task2_positive_slot_better=int((t2.positive_slot_error_mm < 0).sum())))
    pd.DataFrame(counts).to_csv(out/'condition_counts.csv', index=False)
    pd.DataFrame(cases).to_csv(out/'update_geometry.csv', index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = color_delta[color_delta.reference == 'OFF']
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for row, model in enumerate(sorted(raw.model.unique())):
        for col, (task, metric, title) in enumerate([
            ('Task2', 'planar_rmse_mm', 'Task2 planar RMSE'),
            ('Task2', 'positive_slot_error_mm', 'Task2 positive slot-direction error'),
            ('Task1', 'planar_rmse_mm', 'Task1 planar RMSE')]):
            ax = axes[row, col]
            for offset, candidate, color in [(-.18, 'GLOBAL', '#2563eb'), (.18, 'MODULE', '#e76f00')]:
                values = d[(d.model == model) & (d.task == task) & (d.candidate == candidate)].set_index('color').reindex(COLORS)
                ax.bar(np.arange(5)+offset, values[metric], width=.34, label=candidate, color=color)
            ax.set_xticks(np.arange(5), COLORS); ax.axhline(0, color='black', linewidth=1)
            ax.set_title(f'{model}: {title}'); ax.set_ylabel('After candidate minus after OFF (URDF mm)')
            ax.grid(axis='y', alpha=.25); ax.legend()
    fig.suptitle('One fresh-Adam step; lower favors candidate; recorded training-domain observations')
    fig.savefig(out/'module_pcgrad_screen.png', dpi=160); fig.savefig(out/'module_pcgrad_screen.pdf'); plt.close(fig)
    return macro


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-from', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--model', action='append', required=True)
    parser.add_argument('--lr', type=float, default=2e-6)
    parser.add_argument('--noise-draws', type=int, default=3)
    parser.add_argument('--max-conditions', type=int)
    parser.add_argument('--save-actions', action='store_true', help='Retain all four raw action forecasts and exact context/noise metadata.')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', force=True)
    handler = logging.FileHandler(out/'run.log'); handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    logging.getLogger().addHandler(handler)
    torch.set_num_threads(8)
    old = json.loads(args.plan_from.read_text())
    assert old['config']['batch_size'] == 16 and old['config']['probe_size'] == 2
    assert old['config']['sources'] == ['branch']
    plan = old['plan'][:args.max_conditions] if args.max_conditions else old['plan']
    assert all(i['source'] == 'branch' for i in plan)
    roots = {t: Path(old['dataset_roots'][t.lower()]) for t in ['Task1', 'Task2']}
    parts = {t: {int(ep): p.sort_values('frame_index') for ep, p in table(r).groupby('episode_index')}
             for t, r in roots.items()}
    geometry = json.loads(Path('outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation/validation.json').read_text())
    fk = URDFFK(geometry['urdf']); checks = fk.validate()
    assert digest(geometry['urdf']) == geometry['urdf_sha256']
    normal = np.array(geometry['table_plane_normal']); plane = np.eye(3)-np.outer(normal, normal)
    slot_frame = pd.read_csv('outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation/task1_slot_references.csv')
    slots = {r.color: np.array([r.x_m, r.y_m, r.z_m]) for r in slot_frame.itertuples()
             if r.source == 'branch' and r.tcp_local_z_offset_m == 0}
    manifest = dict(config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, plan=plan,
        source_plan_sha256=digest(args.plan_from), source_sha256=digest(__file__),
        projection_source_sha256=digest(Path(__file__).parents[1]/'train/smolvla_module_pcgrad.py'),
        training='Identical32-sample task-balanced standard FM gradients; microbatch8, valid-frame accumulation; original episode padding, NO added phase mask or geometric loss. Only projection grouping differs.',
        sampling='Reuse strictly qualified branch-descent update anchors;16 update+2 disjoint probe episodes/task. Same color/relative phase. This is a diagnostic sampling distribution.',
        action_probe='Per disjoint probe episode, anchor=max(qualified descent start, GT opening-47), generate one50-action chunk, score final15 frames through GT opening. Three fixed noise draws.',
        optimizer=f'One fresh AdamW step from original weights for EVERY condition/candidate; lr{args.lr:g}, betas(.9,.95),eps1e-8,wd1e-10,clip10. No cumulative training or inherited moments.',
        primary_metrics=['Task2 planar_rmse_mm', 'Task2 positive_slot_error_mm', 'Task1 planar_rmse_mm'],
        limitations=['Update and probe episodes disjoint per condition, but historical training overlap is not excluded; no unseen generalization.',
            'Fresh-optimizer one-step screening does not predict long-run convergence.',
            'Repeated conditions share episodes; noise draws and phases are not independent robot trials.',
            'Recorded observations; commanded URDF gripper-frame positions, not actual block/contact/motor dynamics.',
            'Task1 descent boundaries inferred from candidate URDF, not exhaustive manual contact annotation.',
            'One original training seed; exploratory selection after earlier null results.'],
        decision='Do not launch long training solely because update geometry changes; inspect Task2 position/direction and Task1 retention together.')
    write(out/'manifest.json', manifest)
    for path in [Path(__file__), Path(__file__).parents[1]/'train/smolvla_module_pcgrad.py']:
        (out/path.name).write_bytes(path.read_bytes())
    if args.plan_only:
        print('Conditions/model:', len(plan)); return
    datasets = {t: LeRobotDataset('eslab1234/'+roots[t].name, root=roots[t],
                                delta_timestamps={'action': [i/30 for i in range(50)]}, return_uint8=True) for t in roots}
    cache, rows, case_rows, module_rows = {}, [], [], []
    def sample(task, index):
        if (task, index) not in cache:
            cache[task, index] = datasets[task][index]
        return cache[task, index]
    for spec in args.model:
        model, checkpoint = spec.split('=', 1)
        logging.info('Loading %s', model)
        policy = load_policy_preserving_checkpoint_dtype(checkpoint, 'cuda').eval()
        expert = extract_parameter_groups(policy)['expert_all']
        for p in policy.parameters(): p.requires_grad_(False)
        for p in expert: p.requires_grad_(True); p.data = p.data.float()
        named = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
        names, params = [n for n, _ in named], [p for _, p in named]
        assert len(params) == 153 and sum(p.numel() for p in params) == 99849312
        groups = parameter_module_groups(names); assert len(groups) == 21
        processor, postprocessor = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=checkpoint)
        originals = [p.detach().clone() for p in params]
        weight_hash = digest(Path(checkpoint)/'model.safetensors')
        manifest.setdefault('model_audit', {})[model] = dict(path=checkpoint, weight_sha256=weight_hash,
            common153_fp32_expert_tensors=True, modules={k: [names[i] for i in v] for k, v in groups.items()})
        write(out/'manifest.json', manifest)
        def restore():
            with torch.no_grad():
                for p, original in zip(params, originals, strict=True): p.copy_(original)
            policy.zero_grad(set_to_none=True); policy.reset()
        started = time.monotonic()
        for condition_id, item in enumerate(plan):
            restore()
            raw, action_contexts, probe_raw = {}, [], []
            for ti, task in enumerate(['Task1', 'Task2']):
                update = [c for c in item[task] if c['role'] == 'update']
                probe = [c for c in item[task] if c['role'] == 'probe']
                assert len(update) == 16 and len(probe) == 2
                assert not ({c['episode'] for c in update} & {c['episode'] for c in probe})
                raw[task] = [sample(task, c['index']) for c in update]
                assert all(int(s['episode_index']) == c['episode'] and int(s['frame_index']) == c['frame']
                           for s, c in zip(raw[task], update, strict=True))
                assert all(('place each block separately' in s['task']) == (task == 'Task1') for s in raw[task])
                for j, c in enumerate(probe):
                    anchor = max(c['start_frame'], c['release_frame']-47)
                    index = int(parts[task][c['episode']].iloc[anchor]['index'])
                    for draw in range(args.noise_draws):
                        action_contexts.append(dict(task=task, episode=c['episode'], color=item['color'],
                            frame=anchor, horizon=min(50, c['end_frame']-anchor+1),
                            release_offset=c['release_frame']-anchor, noise_draw=draw,
                            seed=item['seed']+400000+ti*10000+j*1009+draw*100003))
                        probe_raw.append(sample(task, index))
            assert all(c['release_offset'] >= 14 for c in action_contexts)
            action_batch = prepare_torch_batch(probe_raw, processor, torch.device('cuda')); action_batch.pop('action', None)
            action_noise = torch.stack([torch.randn(50, 32, generator=torch.Generator().manual_seed(c['seed']))
                                        for c in action_contexts]).cuda()
            def infer():
                policy.reset()
                with torch.inference_mode():
                    pred = postprocessor(policy.predict_action_chunk(dict(action_batch), noise=action_noise.clone())).cpu().numpy()
                assert np.isfinite(pred).all()
                return pred
            before = infer()
            g = []
            losses = []
            for task in ['Task1', 'Task2']:
                noise, times = fm_randomness(16, item['seed'], 'cuda')
                grad, loss = compute_accumulated_task_gradient(policy, params, raw[task], processor,
                    noise, times, 8, torch.device('cuda'), valid_frame_accumulation=True)
                g.append(grad); losses.append(loss)
            a, b, dot, cosine, conflict = compute_pcgrad(*g)
            ma, mb, info = compute_module_pcgrad(*g, groups)
            candidates = {'OFF': [.5*(x+y) for x, y in zip(*g, strict=True)],
                          'GLOBAL': [.5*(x+y) for x, y in zip(a, b, strict=True)],
                          'MODULE': [.5*(x+y) for x, y in zip(ma, mb, strict=True)]}
            common = dict(model=model, condition=condition_id, color=item['color'], phase=item['phase'], repeat=item['repeat'])
            case = dict(**common, global_cosine=cosine, global_conflict=bool(conflict),
                        negative_modules=sum(r['conflict'] for r in info),
                        update_loss_Task1=losses[0], update_loss_Task2=losses[1])
            module_rows.extend([dict(**common, **r) for r in info])
            forecasts = {'BEFORE': before}
            off_updates = None
            for candidate, grads in candidates.items():
                restore()
                opt = torch.optim.AdamW(params, lr=args.lr, betas=(.9, .95), eps=1e-8, weight_decay=1e-10)
                for p, grad in zip(params, grads, strict=True): p.grad = grad
                case[candidate+'_preclip_norm'] = float(torch.nn.utils.clip_grad_norm_(params, 10.))
                opt.step(); opt.zero_grad(set_to_none=True)
                updates = [(p.detach()-original) for p, original in zip(params, originals, strict=True)]
                if candidate == 'OFF':
                    off_updates = updates
                else:
                    angle, difference = angle_and_difference(off_updates, updates)
                    case[candidate+'_update_angle_vs_OFF'] = angle
                    case[candidate+'_update_relative_l2_vs_OFF'] = difference
                    if candidate == 'GLOBAL' and not conflict:
                        assert all(torch.equal(x, y) for x, y in zip(off_updates, updates, strict=True))
                forecasts[candidate] = infer()
                if candidate == 'GLOBAL' and not conflict:
                    assert np.array_equal(forecasts['GLOBAL'], forecasts['OFF'])
                del opt, updates
            restore()
            assert all(torch.equal(p, original) for p, original in zip(params, originals, strict=True))
            if args.save_actions:
                np.savez_compressed(out/f'{model}_{condition_id:03d}_actions.npz', **forecasts)
                write(out/f'{model}_{condition_id:03d}_contexts.json', action_contexts)
            for candidate, predictions in forecasts.items():
                scores = action_scores(predictions, action_contexts, parts, fk, plane, slots)
                rows.extend([dict(**common, candidate=candidate, **{k: v for k, v in r.items() if k != 'color'})
                             for r in scores.to_dict('records')])
            case_rows.append(case)
            pd.DataFrame(rows).to_csv(out/'forecast_scores.csv', index=False)
            pd.DataFrame(case_rows).to_csv(out/'update_geometry.csv', index=False)
            pd.DataFrame(module_rows).to_csv(out/'module_geometry.csv', index=False)
            write(out/'status.json', dict(model=model, completed=condition_id+1, total=len(plan),
                                         elapsed_seconds=time.monotonic()-started, updated=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
            logging.info('%s %d/%d %s %s repeat%d global=%+.3f modules=%d elapsed=%.0fs',
                model, condition_id+1, len(plan), item['color'], item['phase'], item['repeat'],
                cosine, case['negative_modules'], time.monotonic()-started)
            del g, a, b, ma, mb, candidates, off_updates, action_batch, action_noise, raw, forecasts, grad, grads
            gc.collect()
        assert digest(Path(checkpoint)/'model.safetensors') == weight_hash
        del policy, params, expert, named, originals, processor, postprocessor
        gc.collect(); torch.cuda.empty_cache()
    macro = summarize(out, rows, case_rows)
    checks.update(common153_fp32_tensors=True, module_count=21, original_files_unchanged=True,
        all_candidates_start_identical=True, update_probe_episodes_disjoint=True,
        nonconflicting_global_matches_OFF_exactly=True, historical_training_overlap_not_excluded=True,
        held_out=False, closed_loop=False, conditions_per_model=len(plan), noise_draws=args.noise_draws,
        limitations=manifest['limitations'])
    write(out/'validation.json', checks)
    (out/'COMPLETE').write_text('Three-way one-step module-PCGrad screen complete. No trained checkpoint saved.\n')
    print(macro.to_string(index=False))


if __name__ == '__main__':
    main()
