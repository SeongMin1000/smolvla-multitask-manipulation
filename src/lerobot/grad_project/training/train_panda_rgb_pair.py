"""Train the RGB slot/stack expert with ordinary equal-task gradients and a per-step conflict log."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch
from torch.utils.data import DataLoader

from lerobot.grad_project.simulation.panda_three_block_pair import (
    CAMERAS, COLORS, IMAGE_SIZE, PROMPTS, TASKS, layout, make_env, state_vector, view,
)
from lerobot.grad_project.training import train_three_slot_off as base

ROOT = Path("/mnt/sda1/lerobot_experiments/panda_rgb_shuffled_150_slot8_stack4/lerobot")
RUN = Path("/mnt/sda1/lerobot_experiments/panda_rgb150_expert_only_100k_20261130")
STEPS = 100_000
WARMUP = 500
SEED = 42
SAVE = {1, 1000, 5000, *range(10_000, STEPS + 1, 10_000)}
EVALUATE = {10_000, 30_000, 60_000, STEPS}
DEV_SEEDS = range(120, 126)
COLUMNS = ["step", "slot_loss", "stack_loss", "slot_grad_norm", "stack_grad_norm", "dot", "cosine",
           "conflict", "cumulative_conflicts", "conflict_fraction", "mixed_grad_norm", "lr"]


def paired_batches(starts, length, completed):
    for step in range(completed + 1, STEPS + 1):
        rng = np.random.default_rng([SEED, step])
        scenes = rng.integers(len(starts), size=12)
        frames = rng.integers(length, size=12)
        for offsets in starts[scenes].T:
            yield (offsets + frames).tolist()


def rollout(policy, pre, post, seed, task, observe_step=None):
    cfg, _ = layout(seed, task)
    env = make_env(task, seed, IMAGE_SIZE, True, cfg, cameras=CAMERAS)
    try:
        obs = env.reset()
        for camera in CAMERAS:
            env._observables[camera + "_image"].set_enabled(False)
        for _ in range(15):
            obs, *_ = env.step([0., 0., 0., 0., 0., 0., -1.])
        home = obs["robot0_eef_pos"].copy()
        policy.reset()
        torch.manual_seed(SEED + seed)
        lifts = []
        first_goals = []
        stable = 0
        for step in range(1800):
            if step % 10 == 0:
                batch = {"observation.state": torch.from_numpy(state_vector(obs))[None], "task": [PROMPTS[task]]}
                for i, img in enumerate(view(env), 1):
                    batch[f"observation.images.camera{i}"] = torch.from_numpy(img).permute(2,0,1)[None].float()/255
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    actions = post(policy.predict_action_chunk(pre(batch)))[0].float().cpu().numpy()
                if actions.shape != (50, 7) or not np.isfinite(actions).all():
                    raise ValueError("Invalid action chunk")
            obs, *_ = env.step(np.clip(actions[step % 10], -1, 1))
            geo = env.geometry()
            if observe_step is not None:
                observe_step(env, obs, geo, actions[step % 10])
            for i, color in enumerate(COLORS):
                if color not in lifts and geo["positions"][color][2] > cfg["table_z"] + env.half[2] + .020:
                    if env._check_grasp(env.robots[0].gripper, env.blocks[color]):
                        lifts.append(color)
                if geo[task+"_each"][i] and color not in first_goals:
                    first_goals.append(color)
            at_home = np.linalg.norm(obs["robot0_eef_pos"] - home) <= .015
            valid = geo[task] and lifts == list(COLORS) and first_goals == list(COLORS) and at_home
            stable = stable + 1 if valid else 0
            if stable >= 10:
                break
        return dict(seed=seed, task=task, steps=step+1, lifted=lifts, placed_order=first_goals,
                    final_at_goal=geo[task+"_each"], success=stable >= 10)
    finally:
        env.close()


def evaluate(step, policy, pre, post, run=RUN):
    dest = run/f"dev_{step:06}.json"
    if step not in EVALUATE or dest.exists():
        return
    policy.eval()
    try:
        with torch.random.fork_rng(devices=[0]):
            rows = [rollout(policy, pre, post, seed, task) for seed in DEV_SEEDS for task in TASKS]
        base.write_json(dest, rows)
    finally:
        policy.reset()
        policy.train()


def paired_dataset():
    ds = base.LeRobotDataset("local/panda_rgb_shuffled_150", root=ROOT, video_backend="pyav",
                             delta_timestamps={"action": [i/20 for i in range(50)]})
    scenarios = ROOT/"meta/scenarios.json"
    rows = json.loads(scenarios.read_text())
    assert ds.num_episodes == len(rows) == 150 and len(ds) == 169200
    starts = []
    for i in range(75):
        pair = rows[2*i:2*i+2]
        assert [r["task"] for r in pair] == list(TASKS)
        assert pair[0]["spawn"] == pair[1]["spawn"] and all(r["seed"] == i and r["frames"] == 1128 for r in pair)
        starts.append([ds.meta.episodes[j]["dataset_from_index"] for j in (2*i, 2*i+1)])
    return ds, np.asarray(starts), scenarios


def train(stop_at):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    ds, starts, scenarios = paired_dataset()
    spec = dict(dataset=str(ROOT), scenarios_sha256=hashlib.sha256(scenarios.read_bytes()).hexdigest(), steps=STEPS,
                base_model="lerobot/smolvla_base", revision=base.REVISION, expert_only=True, pcgrad=False,
                lora=False, trainable_params=99880992, batch=24, slot=12, stack=12, seed=SEED, warmup=WARMUP,
                lr=1e-4, min_lr=1e-5, mixed_precision="bf16", checkpoint_steps=sorted(SAVE),
                evaluation_steps=sorted(EVALUATE), dev_seeds=list(DEV_SEEDS), rollout_horizon=1800,
                action_chunk=50, replan=10, paired_layout_and_frame=True, independent_flow_noise=True)
    manifest = RUN/"run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise RuntimeError("Run manifest mismatch")
    base.write_json(manifest, spec)
    ckpts = RUN/"checkpoints"
    ckpts.mkdir(exist_ok=True)
    latest = max((int(p.name) for p in ckpts.iterdir() if p.is_dir() and p.name.isdecimal()), default=0)
    previous = ckpts/f"{latest:06}"
    model = base.load_hybrid_checkpoint(previous) if latest else base.hybrid_model(expert_only=True)[0]
    model.train()
    cfg = model.config
    cfg.scheduler_decay_steps = STEPS
    pre, post = base.make_smolvla_pre_post_processors(cfg, ds.meta.stats)
    params = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == spec["trainable_params"]
    assert not any(p.requires_grad for p in model.model.vlm_with_expert.vlm.parameters())
    opt = torch.optim.AdamW(params, lr=1e-4, betas=(.9,.95), weight_decay=.01)
    loader = iter(DataLoader(ds, batch_sampler=paired_batches(np.asarray(starts), 1128, latest),
                            num_workers=4, prefetch_factor=2, generator=torch.Generator().manual_seed(SEED)))
    conflicts = log_size = 0
    if latest:
        saved = torch.load(previous/"resume.pt", map_location="cpu", weights_only=True)
        assert saved["step"] == latest
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        conflicts, log_size = saved["conflicts"], saved["log_size"]
        del saved
        print(f"Restored weights, optimizer, RNGs, sampler and counters at step {latest}", flush=True)
        evaluate(latest, model, pre, post)

    metrics = RUN/"step_metrics.csv"
    if log_size and (not metrics.is_file() or metrics.stat().st_size < log_size):
        raise RuntimeError("Checkpoint metrics are missing")
    if metrics.exists():
        with metrics.open("r+b") as fp:
            fp.truncate(log_size)
    start_time = monotonic()
    with metrics.open("a", buffering=1) as fp:
        writer = csv.writer(fp)
        if not log_size:
            writer.writerow(COLUMNS)
        for step in range(latest+1,stop_at+1):
            lr = (1e-4 * step/WARMUP if step <= WARMUP else
                  1e-5 + 4.5e-5 * (1 + math.cos(math.pi * (step-WARMUP)/(STEPS-WARMUP))))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            losses = []
            for task in TASKS:
                raw = next(loader)
                assert all(s == PROMPTS[task] for s in raw["task"])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = model(pre(raw))
                # Keep the two unscaled gradients separate through measurement.
                loss.backward()
                losses.append(float(loss.detach()))
                if task == "slot":
                    slot_grad = [p.grad.detach() for p in params]
                    opt.zero_grad(set_to_none=True)
            g1 = torch.cat([g.flatten() for g in slot_grad])
            g2 = torch.cat([p.grad.flatten() for p in params])
            dot = torch.dot(g1,g2)
            n1,n2 = g1.norm(),g2.norm()
            cosine = dot/(n1*n2).clamp_min(1e-30)
            a,b,d,c = torch.stack([n1,n2,dot,cosine]).tolist()
            if not all(math.isfinite(x) for x in (*losses,a,b,c,d)):
                raise ValueError(f"Nonfinite gradients at step {step}")
            del g1,g2
            torch._foreach_add_([p.grad for p in params],slot_grad)
            torch._foreach_mul_([p.grad for p in params],.5)
            del slot_grad
            norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            conflicts += int(d<0)
            writer.writerow([step,*losses,a,b,d,c,int(d<0),conflicts,conflicts/step,float(norm),lr])
            if step == 1 or step % 20 == 0:
                status = dict(step=step,target=STEPS, conflicts=conflicts, slot_loss=losses[0], stack_loss=losses[1],
                              seconds_per_step=(monotonic()-start_time)/(step-latest))
                base.write_json(RUN/"status.json",status)
            if step in SAVE:
                dest=ckpts/f"{step:06}"
                with TemporaryDirectory(dir=ckpts) as tmp:
                    stage=Path(tmp)/"state"
                    base.export(model,pre,post,stage,expert_only=True)
                    fp.flush()
                    torch.save(dict(step=step,conflicts=conflicts,log_size=fp.tell(),optimizer=opt.state_dict(),
                                    cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),stage/"resume.pt")
                    stage.rename(dest)
                if latest or previous.exists():
                    (previous/"resume.pt").unlink(missing_ok=True)
                previous=dest
                print(f"Saved checkpoint {step}",flush=True)
                evaluate(step,model,pre,post)
    if stop_at==STEPS:
        base.write_json(RUN/"complete.json",dict(step=STEPS,conflicts=conflicts))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--bootstrap",action="store_true",help="Save step one for process-level resume verification.")
    args=parser.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/"train.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(1 if args.bootstrap else STEPS)
