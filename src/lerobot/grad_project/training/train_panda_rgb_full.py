"""Full-weight slot/stack baseline on the same paired Panda frames as the expert-only run."""
import csv
import fcntl
import hashlib
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

import torch
import numpy as np
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from lerobot.grad_project.training import train_panda_rgb_pair as pair

base = pair.base
RUN = pair.RUN.parent / "panda_rgb150_full_ft_100k_20261201"
MICRO = 4
KEEP = {10000, 30000, 60000, 100000}
SAVE = {1, 1000, 5000, 20000} | KEEP
PARTS = ("vision", "connector", "language", "expert", "projections")
GROUPS = (*PARTS, "vlm", "action", "all")


def evaluate(step, model, pre, post):
    pair.evaluate(step, model, pre, post, run=RUN)
    if step not in (30000, 60000, 100000):
        return
    out = RUN / "heldout" / f"{step:06d}"
    out.mkdir(parents=True, exist_ok=True)
    py_state, np_state = random.getstate(), np.random.get_state()
    model.eval()
    try:
        with torch.random.fork_rng(devices=[0]):
            for seed in range(126, 156):
                for task in pair.TASKS:
                    dest = out / f"{seed}-{task}.npz"
                    if dest.exists():
                        continue
                    random.seed(pair.SEED + seed)
                    np.random.seed(pair.SEED + seed)
                    trace = defaultdict(list)
                    setup = {}

                    def record(env, obs, geo, action):
                        if not setup:
                            setup.update(half=env.half.tolist(), center=env.center.tolist(), table_z=env.cfg["table_z"])
                        trace["pos"].append([geo["positions"][c].copy() for c in pair.COLORS])
                        trace["grasp"].append([env._check_grasp(env.robots[0].gripper, env.blocks[c]) for c in pair.COLORS])
                        trace["contact"].append([env.check_contact(env.robots[0].gripper, env.blocks[c]) for c in pair.COLORS])
                        trace["wrist"].append(obs["robot0_eef_pos"].copy())
                        trace["command"].append(action[-1])

                    row = pair.rollout(model, pre, post, seed, task, observe_step=record)
                    partial = dest.with_suffix(".partial.npz")
                    np.savez_compressed(partial, **trace, meta=json.dumps(dict(**row, **setup, checkpoint=step)))
                    partial.replace(dest)
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        model.reset()
        model.train()


def group(name):
    if name.startswith("model.vlm_with_expert.lm_expert."):
        return "expert"
    if not name.startswith("model.vlm_with_expert.vlm."):
        return "projections"
    for key, label in ((".vision_model.", "vision"), (".connector.", "connector"),
                       (".text_model.", "language"), (".lm_head.", "language")):
        if key in name:
            return label
    raise ValueError(f"Unknown VLM parameter {name}")


def measure_and_average(groups, slot):
    """Gram entries use zero for unused gradients; Adam skips weights unused by both tasks."""
    grams = {}
    for name, params in groups.items():
        x = [slot[p] for p in params if slot[p] is not None]
        y = [p.grad for p in params if p.grad is not None]
        products = [torch.dot(slot[p].flatten(), p.grad.flatten()) for p in params
                    if slot[p] is not None and p.grad is not None]
        zero = params[0].new_zeros(())
        dot = torch.stack(products).sum() if products else zero
        xx = torch.stack(torch._foreach_norm(x)).square().sum() if x else zero
        yy = torch.stack(torch._foreach_norm(y)).square().sum() if y else zero
        grams[name] = torch.stack((dot, xx, yy))
        for p in params:
            if p.grad is None:
                p.grad = slot[p]
            elif slot[p] is not None:
                p.grad.add_(slot[p])
            if p.grad is not None:
                p.grad.mul_(0.5)
    grams["vlm"] = grams["vision"] + grams["connector"] + grams["language"]
    grams["action"] = grams["expert"] + grams["projections"]
    grams["all"] = grams["vlm"] + grams["action"]
    return torch.stack([grams[g] for g in GROUPS]).tolist()


def train():
    torch.manual_seed(pair.SEED)
    torch.set_num_threads(2)
    ds, starts, scenarios = pair.paired_dataset()
    ckpts = RUN / "checkpoints"
    ckpts.mkdir(exist_ok=True)
    stage = ckpts / ".pending"
    if stage.exists():
        shutil.rmtree(stage)
    latest = max((int(p.name) for p in ckpts.iterdir() if p.is_dir() and p.name.isdecimal()), default=0)
    previous = ckpts / f"{latest:06d}"
    path, cfg = base.configure()
    cfg.freeze_vision_encoder = cfg.train_expert_only = cfg.use_peft = False
    cfg.train_state_proj = True
    cfg.pretrained_path = path
    cfg.optimizer_lr, cfg.scheduler_decay_lr = 1e-4, 1e-5
    cfg.scheduler_warmup_steps, cfg.scheduler_decay_steps = pair.WARMUP, pair.STEPS
    cfg.optimizer_weight_decay, cfg.optimizer_grad_clip_norm = 0.01, 1.0
    model = (base.load_hybrid_checkpoint(previous) if latest else
             base.SmolVLAPolicy.from_pretrained(path, config=cfg).float().cuda())
    model.config = cfg
    pre, post = base.make_smolvla_pre_post_processors(cfg, ds.meta.stats)
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    groups = defaultdict(list)
    for n, p in params.items():
        groups[group(n)].append(p)
    counts = {g: sum(p.numel() for p in groups[g]) for g in PARTS}
    assert sum(counts.values()) == 402737376 and all(counts.values())
    assert counts["expert"] + counts["projections"] == 99880992
    spec = dict(base_model="lerobot/smolvla_base", revision=base.REVISION, dataset=str(pair.ROOT),
                scenarios_sha256=hashlib.sha256(scenarios.read_bytes()).hexdigest(),
                steps=pair.STEPS, seed=pair.SEED, trainable=counts, lr=1e-4, min_lr=1e-5,
                warmup=pair.WARMUP, weight_decay=.01, betas=[.9, .95], clip=1.0, slot=12, stack=12,
                micro_per_task=MICRO, expert_only=False, freeze_vision=False, lora=False, pcgrad=False,
                amp="bf16", optimizer_weights="float32", loss_reduction="mean_valid_actions_per_task",
                action_chunk=50, replan=10,
                keep=sorted(KEEP), save=sorted(SAVE), dev_seeds=list(pair.DEV_SEEDS),
                heldout_steps=[30000, 60000, 100000], heldout_layout_seeds=list(range(126,156)))
    manifest = RUN / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError("Run configuration changed")
    base.write_json(manifest, spec)
    base.write_json(RUN / "layers.json", {n: {"shape": list(p.shape), "trainable": p.requires_grad}
                                          for n, p in model.named_parameters()})
    print(f"Full FT groups: {counts}", flush=True)
    if latest == pair.STEPS:
        evaluate(latest, model, pre, post)
        base.write_json(RUN / "complete.json", {"step": latest})
        return
    opt = torch.optim.AdamW(params.values(), lr=spec["lr"], betas=(.9, .95), weight_decay=.01, foreach=False)
    loader = iter(DataLoader(ds, batch_sampler=pair.paired_batches(starts, 1128, latest),
                             num_workers=4, prefetch_factor=2, generator=torch.Generator().manual_seed(pair.SEED)))
    conflicts = Counter()
    metrics = RUN / "step_metrics.csv"
    offset = 0
    if latest:
        saved = torch.load(previous / "resume.pt", map_location="cpu", weights_only=True)
        assert latest == saved["step"]
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        conflicts.update(saved["conflicts"])
        offset = saved["log_size"]
        del saved
        evaluate(latest, model, pre, post)
    if offset and (not metrics.exists() or metrics.stat().st_size < offset):
        raise RuntimeError("Checkpoint metrics missing")
    if metrics.exists():
        with metrics.open("r+b") as f:
            f.truncate(offset)
    model.train()
    begin = monotonic()
    with metrics.open("a", buffering=1) as f:
        writer = csv.writer(f)
        if not offset:
            writer.writerow(["step", "slot_loss", "stack_loss", "lr", "mixed_norm"] +
                            [f"{g}_{k}" for g in GROUPS for k in ("dot", "slot_norm", "stack_norm", "cosine", "conflict")])
        for step in range(latest + 1, pair.STEPS + 1):
            lr = (1e-4 * step / pair.WARMUP if step <= pair.WARMUP else
                  1e-5 + 4.5e-5 * (1 + math.cos(math.pi * (step-pair.WARMUP)/(pair.STEPS-pair.WARMUP))))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            losses = []
            for task in pair.TASKS:
                raw = next(loader)
                assert raw["task"] == [pair.PROMPTS[task]] * 12
                batch = pre(raw)
                noise = model.model.sample_noise((12, cfg.chunk_size, cfg.max_action_dim), "cuda")
                time = model.model.sample_time(12, "cuda")
                loss_total = torch.zeros((), device="cuda")
                padding = batch.get("action_is_pad")
                valid = (~padding).sum().clamp_min(1) if padding is not None else None
                for i in range(0, 12, MICRO):
                    chunk = slice(i, i + MICRO)
                    sub = {k: v[chunk] if isinstance(v, (torch.Tensor, list, tuple)) and
                           (not isinstance(v, torch.Tensor) or v.ndim) and len(v) == 12 else v
                           for k, v in batch.items()}
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss, _ = model(sub, noise=noise[chunk], time=time[chunk])
                    weight = (~padding[chunk]).sum() / valid if valid is not None else MICRO / 12
                    loss = loss * weight
                    loss.backward()
                    loss_total += loss.detach()
                losses.append(loss_total.item())
                if task == "slot":
                    slot = {p: p.grad for p in params.values()}
                    opt.zero_grad(set_to_none=True)
            values = []
            for g, (dot, xx, yy) in zip(GROUPS, measure_and_average(groups, slot), strict=True):
                norms = math.sqrt(xx), math.sqrt(yy)
                cosine = dot / max(math.prod(norms), 1e-30)
                if not all(map(math.isfinite, (dot, xx, yy, cosine, *losses))):
                    raise ValueError(f"Nonfinite gradients for {g} at {step}")
                if step == 1 and (xx == 0 or yy == 0):
                    raise RuntimeError(f"Missing {g} gradients")
                conflicts[g] += int(dot < 0)
                values.extend([dot, *norms, cosine, int(dot < 0)])
            del slot
            norm = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
            opt.step()
            writer.writerow([step, *losses, lr, norm.item(), *values])
            if step == 1 or step % 10 == 0:
                base.write_json(RUN / "status.json", dict(step=step, target=pair.STEPS, conflicts=dict(conflicts),
                                losses=losses, seconds_per_step=(monotonic()-begin)/(step-latest),
                                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
            if step in SAVE:
                dest = ckpts / f"{step:06d}"
                stage.mkdir()
                save_file({n: p.detach().cpu().contiguous() for n, p in params.items()}, str(stage/"hybrid.safetensors"))
                base.write_json(stage / "hybrid.json", dict(base_revision=base.REVISION, full_finetune=True))
                cfg.save_pretrained(stage)
                pre.save_pretrained(stage)
                post.save_pretrained(stage)
                if step < pair.STEPS:
                    f.flush()
                    torch.save(dict(step=step, log_size=f.tell(), optimizer=opt.state_dict(), conflicts=dict(conflicts),
                                    cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), stage/"resume.pt")
                stage.rename(dest)
                if previous.exists():
                    if int(previous.name) in KEEP:
                        (previous / "resume.pt").unlink(missing_ok=True)
                    else:
                        shutil.rmtree(previous)
                previous = dest
                print(f"Saved full FT step {step}", flush=True)
                evaluate(step, model, pre, post)
    base.write_json(RUN / "complete.json", {"step": pair.STEPS, "conflicts": dict(conflicts)})


if __name__ == "__main__":
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train()
