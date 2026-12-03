"""Train the shared Panda three-slot policy with ordinary task-gradient averaging."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.grad_project.training import three_slot_goal_xy as goal_xy
from lerobot.grad_project.training import three_slot_moe as moe
from lerobot.grad_project.training.train_five_block_baseline import REVISION, configure, write_json
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

STEPS = 30_000
WARMUP = 500
SEED = 42
CHECKPOINTS = (2500, 5000, 10000, 15000, 20000, 25000, 30000)
ROOT = Path('var/custom_goal_pair/three_slot_25layouts_75ep_20261123/lerobot')
TASKS = ('left', 'center', 'right')


def batches(dataset, start, tasks=TASKS):
    records = json.loads((Path(dataset.root) / 'meta/three_slot_layouts.json').read_text())
    groups = {}
    for record in records:
        episode = dataset.meta.episodes[record['episode_index']]
        assert episode['length'] == 358
        groups.setdefault(record['layout_id'], {})[record['task']] = episode['dataset_from_index']
    assert groups and len(records) == 3 * len(groups) == dataset.meta.total_episodes
    assert all(set(g) == set(TASKS) for g in groups.values())
    starts = np.array([[g[t] for t in tasks] for g in groups.values()])
    for step in range(start + 1, STEPS + 1):
        rng = np.random.default_rng([SEED, step])
        scenes = rng.integers(len(starts), size=8)
        frames = rng.integers(358, size=8)
        for offsets in starts[scenes].T:
            yield (offsets + frames).tolist()


def hybrid_model(device="cuda", use_moe=False, expert_only=False):
    base, config = configure()
    config.device = str(device)
    config.pretrained_path = base
    config.freeze_vision_encoder = config.train_expert_only = expert_only
    config.optimizer_lr, config.scheduler_decay_lr = 1e-4, 1e-5
    config.scheduler_warmup_steps, config.scheduler_decay_steps = WARMUP, STEPS
    config.optimizer_grad_clip_norm, config.optimizer_weight_decay = 1., .01
    model = SmolVLAPolicy.from_pretrained(base, config=config).float().to(device)
    targets = []
    wrapped = model
    if not expert_only:
        targets = [name for name, module in model.named_modules()
                   if name.startswith('model.vlm_with_expert.vlm.model.') and isinstance(module, torch.nn.Linear)]
        wrapped = model.wrap_with_peft(peft_cli_overrides={'target_modules': targets, 'r': 16, 'lora_alpha': 16})
    expert = model.model.vlm_with_expert.lm_expert
    if use_moe:
        moe.install(expert)
    for module in (expert, model.model.state_proj, model.model.action_in_proj, model.model.action_out_proj,
                   model.model.action_time_mlp_in, model.model.action_time_mlp_out):
        module.requires_grad_(True)
    return wrapped, config, len(targets)


def task_batches(loader, pre, tasks=TASKS, repeats=1):
    for task in tasks:
        raw = next(loader)
        if not all(t == f'Put the block into the {task} slot' for t in raw['task']):
            raise ValueError('Dataset task does not match the intended gradient group')
        batch = pre(raw)
        for _ in range(repeats):
            # Reuse the observed frames; each policy forward draws new flow noise and time.
            yield raw, batch.copy()


def export(policy, pre, post, path, use_moe=False, expert_only=False):
    path.mkdir(exist_ok=True, parents=True)
    weights = {name: param.detach().contiguous().cpu() for name, param in policy.named_parameters()
               if param.requires_grad}
    save_file(weights, str(path/'hybrid.safetensors'))
    architecture = dict(base_revision=REVISION, rank=16, alpha=16)
    if expert_only:
        architecture = dict(base_revision=REVISION, expert_only=True)
    if use_moe:
        architecture['moe'] = moe.SPEC
    write_json(path/'hybrid.json', architecture)
    policy.config.save_pretrained(path)
    pre.save_pretrained(path)
    post.save_pretrained(path)


def load_hybrid_checkpoint(path):
    path = Path(path)
    architecture = json.loads((path/'hybrid.json').read_text())
    if architecture == {"base_revision": REVISION, "full_finetune": True}:
        checkpoint, cfg = configure()
        cfg.freeze_vision_encoder = cfg.train_expert_only = False
        model = SmolVLAPolicy.from_pretrained(checkpoint, config=cfg).float().cuda()
        trained = {n for n, p in model.named_parameters() if p.requires_grad}
        saved = load_file(str(path / "hybrid.safetensors"))
        if saved.keys() != trained:
            raise ValueError(f"Incomplete full fine-tuning checkpoint at {path}")
        model.load_state_dict(saved, strict=False)
        return model.eval()
    moe_spec = architecture.pop('moe', None)
    if moe_spec is not None and moe_spec != moe.SPEC:
        raise ValueError(f'Unsupported MoE architecture in {path}')
    expert_only = architecture.pop('expert_only', False)
    expected = dict(base_revision=REVISION) if expert_only else dict(base_revision=REVISION, rank=16, alpha=16)
    assert architecture == expected
    model, _, _ = hybrid_model(use_moe=moe_spec is not None, expert_only=expert_only)
    trained = {n:p for n,p in model.named_parameters() if p.requires_grad}
    saved = load_file(str(path/'hybrid.safetensors'))
    assert saved.keys() == trained.keys()
    with torch.no_grad():
        for name, parameter in trained.items():
            parameter.copy_(saved[name])
    return (model if expert_only else model.get_base_model()).eval()


def evaluate(path, run, tag, count, offset, tasks=TASKS, eval_board_center=None):
    from lerobot.grad_project.simulation.three_slot_experiment import evaluate_checkpoint
    args = SimpleNamespace(device='cuda', output=run, layouts=count, offset=offset,
                           image_size=512, horizon=500, replan=10, eval_board_center=eval_board_center)
    if (run / tag / 'summary.json').is_file():
        return
    with TemporaryDirectory(dir=run) as tmp, torch.random.fork_rng(devices=[0]):
        args.output = Path(tmp)
        evaluate_checkpoint(args, tag, path, select_episode=lambda layout_id, slot: slot in tasks)
        (args.output / tag).rename(run / tag)


def train(run, resume, root=ROOT, repo_id='local/panda_three_slots_75ep', goal_xy_weight=0.0, use_moe=False,
          single_task=None, repeats=1, eval_board_center=None, expert_only=False):
    if single_task is not None and single_task not in TASKS:
        raise ValueError(f'Unknown slot task: {single_task}')
    tasks = TASKS if single_task is None else (single_task,)
    if repeats < 1 or (repeats != 1 and single_task is None):
        raise ValueError('Microbatch repeats above one require a single task.')
    microbatches_per_step = len(tasks) * repeats
    if not math.isfinite(goal_xy_weight) or goal_xy_weight < 0:
        raise ValueError('Invalid goal XY loss weight')
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    dataset = LeRobotDataset(repo_id, root=root.resolve(), video_backend='pyav',
                             delta_timestamps={'action': [i / 20 for i in range(50)]})
    assert len(dataset) == dataset.meta.total_episodes * 358
    if resume and (run/'run.json').exists():
        previous = json.loads((run/'run.json').read_text())
        if tuple(previous['tasks']) != tasks:
            raise ValueError(f"Cannot resume tasks {previous['tasks']} as {tasks}")
        if previous.get('microbatch_repeats', 1) != repeats:
            raise ValueError('Cannot resume with a different number of microbatch repeats.')
        assert Path(previous['dataset']).resolve() == root.resolve()
        assert previous.get('goal_xy_weight', 0.0) == goal_xy_weight
        if previous.get('expert_only', False) != expert_only:
            raise ValueError('Cannot resume using a different set of trainable modules.')
        if previous.get('eval_board_center') != eval_board_center:
            raise ValueError('Cannot resume with a different evaluation board center.')
        assert previous.get('moe') == (moe.SPEC if use_moe else None)
    run.mkdir(parents=True, exist_ok=resume)
    saved = torch.load(run/'latest.pt', map_location='cpu', weights_only=True) if resume and (run/'latest.pt').is_file() else None
    start = saved['step'] if saved else 0
    loader = iter(DataLoader(dataset, batch_sampler=batches(dataset, start, tasks), num_workers=4, prefetch_factor=2,
                             generator=torch.Generator().manual_seed(SEED)))
    policy, config, target_count = hybrid_model(use_moe=use_moe, expert_only=expert_only)
    base_policy = policy if expert_only else policy.get_base_model()
    expert_layers = base_policy.model.vlm_with_expert.lm_expert.layers
    pre, post = make_smolvla_pre_post_processors(config, dataset.meta.stats)
    params = {n: p for n, p in policy.named_parameters() if p.requires_grad}
    if goal_xy_weight:
        readout, labels, head_shape = goal_xy.initialize(base_policy, root)
        params.update({f'goal_xy.{n}': p for n, p in readout.head.named_parameters()})
    opt = torch.optim.AdamW(params.values(), lr=1e-4, betas=(.9, .95), weight_decay=.01)
    if saved:
        if 'checkpoint' in saved:
            saved['params'] = load_file(str(run/'checkpoints'/saved['checkpoint']/'hybrid.safetensors'))
        assert set(params) == set(saved['params'])
        with torch.no_grad():
            for n, v in params.items():
                v.copy_(saved['params'][n])
        opt.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state(saved['cuda_rng'])
        del saved
    spec = dict(steps=STEPS, pcgrad=False, seed=SEED, base_revision=REVISION, dataset=str(root),
                tasks=tasks, effective_batch=8*microbatches_per_step, microbatch=8, lora_rank=16, lora_alpha=16, lora_dropout=0,
                vlm_lora_linears=target_count, trainable_params=sum(v.numel() for v in params.values()),
                lr=1e-4, min_lr=1e-5, warmup=WARMUP, checkpoints=CHECKPOINTS, eval_dev_ids=[0,4],
                eval_final_ids=[5,29], action_chunk=50, replan=10, horizon=500, fps=20)
    if expert_only:
        spec.update(expert_only=True, lora_rank=0, lora_alpha=0, freeze_vision_encoder=True,
                    train_state_proj=True, frozen_vlm_params=sum(p.numel() for p in base_policy.model.vlm_with_expert.vlm.parameters()))
        assert not any(p.requires_grad for p in base_policy.model.vlm_with_expert.vlm.parameters())
    if eval_board_center is not None:
        spec['eval_board_center'] = eval_board_center
    if repeats > 1:
        spec['microbatch_repeats'] = repeats
    if goal_xy_weight:
        spec.update(goal_xy_weight=goal_xy_weight, goal_xy_token_shape=head_shape,
                    goal_xy_origin_m=goal_xy.ORIGIN, goal_xy_scale_m=goal_xy.SCALE_M)
    if use_moe:
        spec['moe'] = moe.SPEC
    write_json(run/'run.json', spec)
    print(json.dumps(spec), flush=True)
    policy.train()
    if resume and start in (2500, 5000, 10000, 20000, 30000):
        evaluate(run/'checkpoints'/f'{start:06d}', run, f'dev_{start:06d}', 5, 0, tasks, eval_board_center)
    began = monotonic()
    for step in range(start + 1, STEPS + 1):
        lr = (1e-4 * step / WARMUP if step <= WARMUP else
              1e-5 + 4.5e-5 * (1 + math.cos(math.pi * (step-WARMUP)/(STEPS-WARMUP))))
        opt.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)
        losses = []
        xy_metrics = []
        inputs = task_batches(loader, pre, tasks, repeats)
        if use_moe:
            inputs = list(inputs)
            counts = moe.effective_batch_counts(policy, expert_layers, (b for _, b in inputs))
            fractions = counts / counts.sum(-1, keepdim=True)
            replay_counts = torch.zeros_like(counts)
            balance_value = 0.
        for raw, batch in inputs:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                if goal_xy_weight:
                    (action_loss, _), prediction = readout.run(base_policy, batch, policy)
                else:
                    action_loss, _ = policy(batch)
            loss = action_loss
            if goal_xy_weight:
                target = labels[raw['episode_index'].view(-1)].to(prediction.device)
                delta = prediction.float() - target
                xy_loss = torch.nn.functional.smooth_l1_loss(prediction.float(), target)
                loss = loss + goal_xy_weight * xy_loss
                xy_metrics.append((float(xy_loss.detach()), float(delta.detach().norm(dim=1).mean()) * 100))
            objective = loss / microbatches_per_step
            if use_moe:
                selection, probabilities = moe.take_stats(expert_layers)
                replay_counts += selection
                contribution = moe.balance_contribution(probabilities, counts)
                objective = objective + moe.SPEC['balance_weight'] * contribution
                balance_value = balance_value + contribution.detach()
            objective.backward()
            losses.append(float(action_loss.detach()))
        if use_moe and not torch.equal(counts, replay_counts):
            raise RuntimeError('MoE count pass and differentiated forwards routed different tokens')
        if step == start + 1:
            components = ('lm_expert', 'state_proj', 'action_in_proj', 'action_out_proj', 'action_time_mlp_in', 'action_time_mlp_out')
            if not expert_only:
                components += ('vision_model', 'text_model', 'connector')
            for component in components:
                assert any(component in n and p.grad is not None and p.grad.abs().max().item() > 0
                           for n, p in params.items()), component
            if use_moe:
                for layer in expert_layers:
                    for projection in (layer.mlp.router, layer.mlp.scaler):
                        assert projection.weight.grad is not None and projection.weight.grad.norm().item() > 0
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
        if expert_only and step == start + 1:
            vlm = base_policy.model.vlm_with_expert.vlm
            assert not vlm.training and all(p.grad is None for p in vlm.parameters())
            versions = [p._version for p in vlm.parameters()]
            probes = []
            for component in components:
                weight = next(p for n,p in params.items() if component in n and p.grad is not None and p.grad.abs().max() > 0)
                idx = weight.grad.abs().argmax()
                probes.append((weight, idx, weight.detach().flatten()[idx].item()))
        opt.step()
        if expert_only and step == start + 1:
            assert versions == [p._version for p in vlm.parameters()]
            assert all(weight.detach().flatten()[idx].item() != before for weight,idx,before in probes)
            print('Verified frozen VLM and optimizer updates to ' + ', '.join(components), flush=True)
        if step == 1 or step % 20 == 0:
            task_losses = {task:sum(losses[i*repeats:(i+1)*repeats])/repeats for i,task in enumerate(tasks)}
            status = dict(step=step, steps=STEPS, task_loss=task_losses, lr=lr,
                          grad_norm=float(norm), elapsed_s=monotonic()-began)
            if repeats > 1 and step == 1:
                status['microbatch_losses'] = losses
            if goal_xy_weight:
                status.update(goal_xy_loss=float(np.mean(xy_metrics, axis=0)[0]),
                              goal_xy_mean_distance_mm=float(np.mean(xy_metrics, axis=0)[1]))
            if use_moe:
                status.update(balance_loss=balance_value.item(), expert_fraction_by_layer=fractions.tolist(),
                              peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2)
            write_json(run/'status.json', status)
            print(json.dumps(status), flush=True)
        if step == 1:
            # Check the exact export and inference entry point before committing hours of training.
            with TemporaryDirectory(dir=run) as tmp, torch.random.fork_rng(devices=[0]), torch.no_grad():
                export(policy, pre, post, Path(tmp), use_moe, expert_only)
                restored = load_hybrid_checkpoint(tmp)
                probe = {k:v[:1] for k,v in batch.items() if isinstance(v,torch.Tensor)}
                noise = torch.randn(1, config.chunk_size, config.max_action_dim, device='cuda')
                expected = base_policy.eval().predict_action_chunk(probe, noise=noise.clone())
                actual = restored.predict_action_chunk(probe, noise=noise.clone())
                torch.testing.assert_close(actual, expected, rtol=5e-4, atol=2e-4)
                del restored
            policy.train()
            print('Verified hybrid checkpoint reload and fixed-noise action predictions', flush=True)
        if step in CHECKPOINTS:
            path = run/'checkpoints'/f'{step:06d}'
            temp = path.with_suffix('.pending')
            export(policy, pre, post, temp, use_moe, expert_only)
            if goal_xy_weight:
                torch.save(dict(shape=head_shape, weights=readout.head.state_dict()), temp/'goal_xy.pt')
            if not path.exists():
                temp.rename(path)
            state = dict(step=step, optimizer=opt.state_dict(), cpu_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state())
            if (expert_only or use_moe or single_task is not None) and not goal_xy_weight:
                state['checkpoint'] = path.name  # The same weights are already in this checkpoint.
            else:
                state['params'] = {n: p.detach().cpu() for n,p in params.items()}
            torch.save(state, run/'latest.tmp')
            (run/'latest.tmp').replace(run/'latest.pt')
            del state
            if step in (2500, 5000, 10000, 20000, 30000):
                evaluate(path, run, f'dev_{step:06d}', 5, 0, tasks, eval_board_center)
    evaluate(run/'checkpoints'/f'{STEPS:06d}', run, 'final_test', 25, 5, tasks, eval_board_center)
    write_json(run/'complete.json', dict(steps=STEPS))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dataset-root', type=Path, default=ROOT)
    parser.add_argument('--repo-id', default='local/panda_three_slots_75ep')
    parser.add_argument('--goal-xy-weight', type=float, default=0.0)
    parser.add_argument('--expert-only', action='store_true', help='Freeze the entire VLM and train the action expert and projections.')
    parser.add_argument('--moe', action='store_true', help='Upcycle every action FFN with paper Eq. 11.')
    parser.add_argument('--eval-board-center', nargs=2, type=float, metavar=('X', 'Y'),
                        help='Hold the board at this XY position in metres during rollouts.')
    parser.add_argument('--single-task', choices=TASKS, help='Train and evaluate only the selected slot.')
    parser.add_argument('--microbatch-repeats', type=int, default=1,
                        help='Number of independent flow draws on each single-task batch before updating.')
    args = parser.parse_args()
    train(args.run, args.resume, args.dataset_root, args.repo_id, args.goal_xy_weight, args.moe,
          args.single_task, args.microbatch_repeats, args.eval_board_center, args.expert_only)
