"""Real-checkpoint execution proof for the isolated LoRA-SP port, not efficacy training."""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import logging
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.training.lora_sp import (
    LoRASPConfig,
    auxiliary_loss,
    collect_auxiliary,
    inject,
    load_checkpoint,
    save_checkpoint,
    select_mask,
)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(parameters) -> str:
    h = hashlib.sha256()
    for name, p in parameters:
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main() -> None:
    import pandas as pd

    root = lerobot_root()
    sys.path.insert(0, str(root / "project/scripts/tools"))
    from analyze_smolvla_gradient_conflict import prepare_torch_batch
    from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--routing-rule", choices=["paper", "upstream"], default="paper")
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--keep-checkpoint", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.steps <= 12:
        parser.error("This execution proof permits1..12 smoke updates only")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    logging.getLogger().addHandler(logging.FileHandler(out / "run.log"))
    pair = root / "outputs/train/smolvla_575base_original865_fullft_pcgrad_pair_10k_20261019"
    original = json.loads((pair / "experiment_manifest.json").read_text())
    parent = (args.parent or Path(original["processor"])).resolve()
    cfg = LoRASPConfig(rank=args.rank, alpha=2 * args.rank, routing_rule=args.routing_rule)
    sources = [
        Path(__file__),
        root / "src/lerobot/grad_project/training/lora_sp.py",
        root / "project/scripts/tools/check_smolvla_lora_sp_port.py",
    ]
    manifest = {
        "parent": str(parent),
        "parent_sha256": sha(parent / "model.safetensors"),
        "config": dataclasses.asdict(cfg),
        "steps": args.steps,
        "recipe": "Execution smoke only: frozen base, train shared banks/routers,4 recorded samples/step, AdamW1e-4, FP32 weights/BF16 compute; no PCGrad/RWFM/augmentation/upload.",
        "paper_result_reproduction": False,
        "efficacy_evaluation": False,
        "source_sha256": {str(p): sha(p) for p in sources},
    }
    write(out / "manifest.json", manifest)
    scores = torch.tensor([[0.8, 0.5, 0.1]])
    energy = scores.square()
    masks = {name: select_mask(scores, 0.9, name) for name in ["paper", "upstream"]}
    write(
        out / "routing_audit.json",
        {
            name: {
                "mask": mask.tolist(),
                "retained_score_energy": float((energy * mask).sum() / energy.sum()),
            }
            for name, mask in masks.items()
        },
    )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no checkpoint training proof performed")
    torch.manual_seed(20261022)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    policy = load_policy_preserving_checkpoint_dtype(parent, "cuda").float().eval()
    processor, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=parent)
    dataset = LeRobotDataset(
        original["dataset"],
        root=Path(original["data_root"]),
        return_uint8=True,
        video_backend="torchcodec",
        delta_timestamps={"action": [i / 30 for i in range(50)]},
    )
    episodes = pd.read_parquet(
        Path(original["data_root"]) / "meta/episodes/chunk-000/file-000.parquet"
    ).set_index("episode_index")
    raw, selections = [], []
    # Do not optimize on the repeatedly used locked evaluation episodes, even for this smoke.
    for episode in [625, 626, 745, 746]:
        assert episode not in original["excluded_episodes"]
        row = episodes.loc[episode]
        length = int(row.dataset_to_index - row.dataset_from_index)
        frame = min(30, max(0, length - 50))
        sample = dataset[int(row.dataset_from_index) + frame]
        assert int(sample["episode_index"]) == episode and sample["action"].shape == (50, 6)
        raw.append(sample)
        selections.append({"episode": episode, "frame": frame, "task": sample["task"]})
    assert len({s["task"] for s in raw}) == 2
    write(
        out / "smoke_samples.json",
        {
            "samples": selections,
            "not_held_out": True,
            "discarded_after_execution_proof": not args.keep_checkpoint,
        },
    )
    del dataset
    batch = prepare_torch_batch(raw, processor, torch.device("cuda"))
    generator = torch.Generator().manual_seed(20261022)
    probe_noise = torch.randn(4, 50, 32, generator=generator).cuda()
    probe_time = torch.tensor([0.2, 0.4, 0.6, 0.8], device="cuda")

    def forecast():
        policy.eval()
        policy.reset()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            return post(policy.predict_action_chunk(batch, noise=probe_noise.clone())).float().cpu()

    before = forecast()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        initial_native_loss, _ = policy(batch, noise=probe_noise, time=probe_time)
    layout = inject(policy, cfg)
    write(out / "module_layout.json", layout)
    after_injection = forecast()
    assert torch.equal(before, after_injection), "Zero-bank injection changed original forecasts"
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        injected_native_loss, _ = policy(batch, noise=probe_noise, time=probe_time)
    assert torch.equal(initial_native_loss, injected_native_loss)
    frozen_before = fingerprint((n, p) for n, p in policy.named_parameters() if not p.requires_grad)
    adapter_before = fingerprint((n, p) for n, p in policy.named_parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=1e-4)
    rows = []
    for step in range(args.steps):
        policy.train()
        optimizer.zero_grad(set_to_none=True)
        collect_auxiliary(policy, True)
        noise = torch.randn(4, 50, 32, generator=torch.Generator().manual_seed(20261022 + step)).cuda()
        times = torch.tensor([0.2, 0.4, 0.6, 0.8], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            task_loss, _ = policy(batch, noise=noise, time=times)
            aux, stats = auxiliary_loss(policy)
            loss = task_loss + aux
        assert torch.isfinite(loss)
        loss.backward()
        trainable = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
        assert all(p.grad is None for p in policy.parameters() if not p.requires_grad)
        assert all(bool(torch.isfinite(p.grad).all()) for _, p in trainable if p.grad is not None)
        gradients = dict.fromkeys(layout["groups"], 0.0)
        for name, parameter in trainable:
            group = (
                "vision"
                if ".vision_model." in name
                else "action_expert"
                if ".lm_expert." in name
                else "language"
            )
            if parameter.grad is not None:
                gradients[group] += float(parameter.grad.float().square().sum())
        assert all(value > 0 for value in gradients.values()), gradients
        torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 10)
        optimizer.step()
        rows.append(
            {
                "step": step + 1,
                "task_loss": float(task_loss.detach()),
                "aux_loss": float(aux.detach()),
                **stats,
                **{f"{name}_gradient_l2": math.sqrt(value) for name, value in gradients.items()},
            }
        )
        collect_auxiliary(policy, False)
        logging.info(
            "Smoke update%d/%d: FM %.6f, aux %.6f",
            step + 1,
            args.steps,
            rows[-1]["task_loss"],
            rows[-1]["aux_loss"],
        )
    pd.DataFrame(rows).to_csv(out / "smoke_updates.csv", index=False)
    assert fingerprint((n, p) for n, p in policy.named_parameters() if not p.requires_grad) == frozen_before
    assert fingerprint((n, p) for n, p in policy.named_parameters() if p.requires_grad) != adapter_before
    trained = forecast()
    delta = float((trained - before).abs().max())
    assert delta > 0 and torch.isfinite(trained).all()
    checkpoint = out / "execution_only_checkpoint"
    save_checkpoint(policy, checkpoint, cfg, processor, post)
    checkpoint_sha = sha(checkpoint / "model.safetensors")
    np.savez_compressed(
        out / "forecast_probes.npz",
        baseline=before.numpy(),
        zero_bank=after_injection.numpy(),
        trained=trained.numpy(),
    )
    peak_memory = torch.cuda.max_memory_allocated()
    del policy, optimizer, batch, task_loss, aux, loss, trainable
    gc.collect()
    torch.cuda.empty_cache()
    policy = load_checkpoint(checkpoint, "cuda")
    restored_processor, restored_post = make_pre_post_processors(
        policy_cfg=policy.config, pretrained_path=checkpoint
    )
    batch = prepare_torch_batch(raw, restored_processor, torch.device("cuda"))
    processor, post = restored_processor, restored_post
    restored = forecast()
    assert torch.equal(restored, trained), "Saved/reloaded action chunk changed"
    assert sha(parent / "model.safetensors") == manifest["parent_sha256"]
    assert all(sha(Path(p)) == digest for p, digest in manifest["source_sha256"].items())
    report = {
        "complete": True,
        "parent_unchanged": True,
        "injected_modules": layout["modules"],
        "trainable_elements": layout["trainable_elements"],
        "zero_bank_prediction_max_abs": 0.0,
        "zero_bank_native_loss_max_abs": 0.0,
        "all_three_module_groups_have_gradients": True,
        "frozen_base_unchanged_after_smoke": True,
        "adapter_parameters_changed": True,
        "after_smoke_prediction_max_change_command_units": delta,
        "portable_checkpoint_sha256": checkpoint_sha,
        "reload_prediction_max_abs": 0.0,
        "full_policy_weight_files": 1,
        "peak_cuda_allocated_gib": peak_memory / 1024**3,
        "seconds": time.monotonic() - started,
        "routing_rule": args.routing_rule,
        "requires_custom_loader": True,
        "efficacy_evaluated": False,
        "checkpoint_retained": args.keep_checkpoint,
    }
    if not args.keep_checkpoint:
        # Only this newly-created, verified disposable smoke artifact is removed.
        shutil.rmtree(checkpoint)
    write(out / "validation.json", report)
    (out / "COMPLETE").write_text(
        "LoRA-SP execution/serialization proof complete; no efficacy/physical evaluation.\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
