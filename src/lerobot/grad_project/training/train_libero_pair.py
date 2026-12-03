"""Controlled single-task / balanced joint SmolVLA fine-tuning on the native pair."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from lerobot.grad_project.training.libero_pair_data import PairData, ROOT, configure_base
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors


def validate(policy, pre, data):
    result = {}
    policy.eval()
    with torch.random.fork_rng(devices=[0]), torch.no_grad():
        for key in ("A", "B"):
            torch.manual_seed(20261117)
            rng = np.random.default_rng(20261117)
            ids = rng.choice(data.indices[key, "validation"], 32, replace=False)
            values = []
            for start in range(0, 32, 8):
                batch = pre(default_collate([data.sample(key, int(i)) for i in ids[start:start + 8]]))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = policy(batch)
                values.append(float(loss))
            result[key] = float(np.mean(values))
    policy.train()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["A", "B", "joint"], required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--save-every", type=int, default=2500)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=20261116)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    assert args.steps > 0 and args.save_every > 0 and 0 < args.warmup < args.steps
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = PairData()
    base, config = configure_base()
    # Record the custom loop's effective values, rather than inherited base defaults.
    config.optimizer_lr = args.lr
    config.optimizer_betas = (0.9, 0.95)
    config.optimizer_eps = 1e-8
    config.optimizer_weight_decay = 1e-10
    config.optimizer_grad_clip_norm = 10.0
    config.scheduler_warmup_steps = args.warmup
    config.scheduler_decay_steps = args.steps
    config.scheduler_decay_lr = args.lr * 0.05
    config.use_amp = True
    config.push_to_hub = False
    # FP32 master parameters with BF16 autocast prevents sub-ULP BF16 updates.
    policy = SmolVLAPolicy.from_pretrained(base, config=config).float().to("cuda")
    pre, post = make_smolvla_pre_post_processors(config, dataset_stats=data.stats())
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
    manifest = {**vars(args), "output": str(out), "base": base, "batch_size": 16,
                "initialization": "same public base for every run; pilot is never a parent",
                "sampling": "uniform within each task; joint has exactly 8 A + 8 B per update",
                "normalization": "shared training-only stats in data manifest",
                "chunk_size": 50, "n_action_steps": 10, "fps": 20,
                "precision": "FP32 master weights + BF16 autocast", "full_finetuning": True,
                "optimizer": {"name": "AdamW", "lr": args.lr, "betas": [0.9, 0.95],
                              "eps": 1e-8, "weight_decay": 1e-10, "grad_clip_norm": 10.0},
                "scheduler": {"type": "linear_warmup_cosine", "warmup_steps": args.warmup,
                              "total_steps": args.steps, "final_lr": args.lr * 0.05},
                "pcgrad": False, "rwfm": False, "image_augmentation": False,
                "data_manifest": str((ROOT / "manifest.json").resolve()),
                "samples_per_task": {k: args.steps * (8 if args.mode == "joint" else 16) for k in
                                     (("A", "B") if args.mode == "joint" else (args.mode,))}}
    (out / "run.json").write_text(json.dumps(manifest, indent=2))
    validation_before = validate(policy, pre, data)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    log = (out / "metrics.jsonl").open("a", buffering=1)
    log.write(json.dumps({"step": 0, "validation": validation_before}) + "\n")
    probe = policy.model.action_out_proj.weight
    initial_probe = probe.detach().clone()
    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            factor = step / args.warmup
        else:
            factor = 0.05 + 0.95 * (1 + math.cos(math.pi * (step - args.warmup) / (args.steps - args.warmup))) / 2
        lr = args.lr * factor
        for group in optimizer.param_groups:
            group["lr"] = lr
        batch = pre(data.batch(args.mode, rng))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = policy(batch)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss at {step}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 20 == 0 or step == args.steps:
            elapsed = time.monotonic() - started
            record = {"step": step, "loss": float(loss.detach()), "lr": lr, "grad_norm": float(norm),
                      "elapsed_s": elapsed, "eta_s": elapsed / step * (args.steps - step),
                      "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3}
            log.write(json.dumps(record) + "\n")
            (out / "status.json").write_text(json.dumps(record, indent=2))
            print(json.dumps(record), flush=True)
        if step % args.save_every == 0 or step == args.steps:
            validation = validate(policy, pre, data)
            checkpoint = out / "checkpoints" / f"{step:06d}" / "pretrained_model"
            policy.save_pretrained(checkpoint)
            pre.save_pretrained(checkpoint)
            post.save_pretrained(checkpoint)
            changed = float((probe.detach() - initial_probe).abs().max())
            assert changed > 0
            record = {"step": step, "validation": validation, "checkpoint": str(checkpoint),
                      "action_output_max_weight_change": changed}
            log.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            # One replaceable optimizer recovery state, instead of duplicating it per checkpoint.
            torch.save({"step": step, "optimizer": optimizer.state_dict(), "numpy_rng": rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}, out / "latest_optimizer.pt")
    log.close()
    (out / "complete.json").write_text(json.dumps({"steps": args.steps, "elapsed_s": time.monotonic() - started,
                                                  "checkpoint": str(checkpoint)}, indent=2))


if __name__ == "__main__":
    main()
