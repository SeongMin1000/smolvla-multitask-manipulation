"""Bounded native-ten-step position-gradient proof and four-update matched smoke.

Uses the unchanged stock sampler through its undecorated internal entry point.
No rollout, model export, long training, inference-server change or upload.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.tools.position_flow_probe import select_cases
from lerobot.grad_project.training.goal_contrast_preflight import grad_norms
from lerobot.grad_project.training.goal_contrast_train import annotations, load_policy, verify_plan
from lerobot.grad_project.training.lora_sp_long_train import data_fingerprint, prepare
from lerobot.grad_project.training.lora_sp_preflight import fingerprint, sha, write
from lerobot.grad_project.training.position_loss import PositionLoss


def native_final(policy, batch, noise):
    """Exact inference computation with autograd permitted; never reads ground-truth actions."""
    if (
        policy.config.num_steps != 10
        or policy.config.chunk_size != 50
        or not policy.config.use_cache
        or policy.config.adapt_to_pi_aloha
        or policy.config.rtc_config is not None
    ):
        raise ValueError("Only the locked native10step/50command/cache/noRTC/noALOHA path is authorized")
    policy.eval()
    observation = {k: v for k, v in batch.items() if k not in ("action", "action_is_pad")}
    return policy._get_action_chunk(observation, noise=noise)


def select_training(plan):
    records = annotations(plan)
    result = []
    for color in ["Red", "Yellow", "Wood", "Green", "Blue"]:
        for task in (0, 1):
            r = min(
                (r for r in records if r["color"] == color and r["task"] == task), key=lambda r: r["episode"]
            )
            frame = max(r["transport"][0], r["release"] - 40)
            lo = max(0, r["transport"][0] - frame)
            hi = min(50, r["release"] - frame)
            result.append(
                {
                    "partition": "fixed_training",
                    "source": "original865_training",
                    "task": f"Task{task + 1}",
                    "color": color,
                    "episode": r["episode"],
                    "frame": frame,
                    "index": r["offset"] + frame,
                    "release": r["release"],
                    "window": [lo, hi],
                }
            )
    return result


def select_evaluation(plan):
    cases = [
        c
        for c in select_cases(plan)
        if c["partition"] != "training_pairs" and c["protocol"] == "release_chunk" and c["noise_draw"] == 0
    ]
    result = []
    for partition in ["heldout_added", "heldout_clean"]:
        for color in ["Red", "Yellow", "Wood", "Green", "Blue"]:
            for task in ["Task1", "Task2"]:
                candidates = [
                    c
                    for c in cases
                    if c["partition"] == partition and c["color"] == color and c["task"] == task
                ]
                c = dict(min(candidates, key=lambda c: (c["episode"], c["frame"])))
                offset = c["release"] - c["frame"]
                c["window"] = [offset - 15, offset]
                result.append(c)
    return result


def noise_for(case_id, kind, step=0):
    generator = torch.Generator().manual_seed(101030 + 10000 * kind + case_id + 100 * step)
    value = torch.randn(1, 50, 32, generator=generator)
    time_value = torch.rand(1, generator=generator).pow(1 / 1.5) * 0.999 + 0.001
    return value.cuda(), time_value.cuda()


def get_batch(data, case, pre, plan):
    sample = data[case["index"]]
    if int(sample["episode_index"]) != case["episode"] or int(sample["frame_index"]) != case["frame"]:
        raise RuntimeError("Observation/target frame mismatch")
    sample["task"] = plan["prompts"][int(case["task"][-1]) - 1]
    return prepare([sample], pre)


def mask_for(batch, case):
    mask = torch.zeros_like(batch["action_is_pad"], dtype=torch.bool)
    lo, hi = case["window"]
    if not 0 <= lo < hi <= 50:
        raise ValueError("Invalid window")
    mask[:, lo:hi] = True
    mask &= ~batch["action_is_pad"]
    if not bool(mask.any()):
        raise ValueError("Empty valid position band")
    return mask


def metrics(geometry, final, batch, case):
    losses, active, rmse = geometry(final, batch["action"], mask_for(batch, case))
    return losses[active].mean(), float(rmse[active].mean())


def save_forecasts(path, arrays):
    existing = {}
    if path.exists():
        with np.load(path) as old:
            existing = {key: old[key] for key in old.files}
    if set(existing) & set(arrays):
        raise ValueError("Refusing to replace an already saved case")
    pending = path.with_suffix(".writing")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, **existing, **arrays)
    pending.replace(path)


def evaluate(policy, pre, geometry, data, cases, plan, out, mode, step, rows):
    arrays = {}
    with torch.no_grad():
        for case in cases:
            batch = get_batch(data, case, pre, plan)
            noise, _ = noise_for(case["case_id"], 0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                final = native_final(policy, batch, noise)
            loss, rmse = metrics(geometry, final, batch, case)
            rows.append(
                {
                    "mode": mode,
                    "step": step,
                    "case_id": case["case_id"],
                    "partition": case["partition"],
                    "task": case["task"],
                    "color": case["color"],
                    "episode": case["episode"],
                    "source": case["source"],
                    "final_position_loss": float(loss),
                    "final_planar_rmse_mm": rmse,
                }
            )
            arrays[str(case["case_id"])] = final.detach().float().cpu().numpy()
    save_forecasts(out / f"{mode}_{step}_native_actions.npz", arrays)
    pd.DataFrame(rows).to_csv(out / "evaluation_cases.csv", index=False)


def execution_gate(policy, pre, geometry, data, case, plan, out):
    batch = get_batch(data, case, pre, plan)
    noise, _ = noise_for(case["case_id"], 0)
    policy.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        policy.reset()
        stock = policy.predict_action_chunk(dict(batch), noise=noise).float()
    velocities = []

    def capture(_module, _inputs, value):
        value.retain_grad()
        velocities.append(value)

    hook = policy.model.action_out_proj.register_forward_hook(capture)
    try:
        policy.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            final = native_final(policy, batch, noise)
        difference = float((final.detach().float() - stock).abs().max())
        if difference > 1e-5 or len(velocities) != 10 or not final.requires_grad:
            raise RuntimeError(f"Native forward/gradient gate failed: {difference}, {len(velocities)}")
        loss, rmse = metrics(geometry, final, batch, case)
        loss.backward()
        stage_norms = [float(v.grad.float().norm()) if v.grad is not None else 0.0 for v in velocities]
        norms = grad_norms(policy)
        state_gradient = policy.model.state_proj.weight.grad
        state_norm = 0.0 if state_gradient is None else float(state_gradient.float().norm())
        if any(not np.isfinite(v) or v <= 0 for v in stage_norms) or any(v <= 0 for v in norms.values()):
            raise RuntimeError(f"Disconnected gradient: {stage_norms}, {norms}")
        if not np.isfinite(state_norm) or state_norm <= 0:
            raise RuntimeError("State projection gradient is disconnected")
        result = {
            "native_forward_max_abs": difference,
            "denoising_steps": len(velocities),
            "all_steps_receive_gradient": True,
            "velocity_gradient_norms": stage_norms,
            "parameter_gradient_norms": norms,
            "state_projection_gradient_norm": state_norm,
            "initial_final_position_loss": float(loss.detach()),
            "initial_planar_rmse_mm": rmse,
            "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
        }
    finally:
        hook.remove()
        policy.zero_grad(set_to_none=True)
        velocities.clear()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        bad = dict(batch)
        bad["action"] = batch["action"] + 123
        changed = native_final(policy, bad, noise).float()
    result["target_action_taint_max_abs"] = float((changed - stock).abs().max())
    if result["target_action_taint_max_abs"] > 1e-5:
        raise RuntimeError("Ground-truth actions leaked into generation")
    write(out / "execution_gate.json", result)
    return result


def run(plan_path, out, updates=4):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if not 1 <= updates <= 4:
        raise ValueError("Only the authorized four-update implementation smoke is allowed")
    plan = json.loads(plan_path.read_text())
    verify_plan(plan)
    out.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(out / "run.log")],
        force=True,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    checkpoint = Path(plan["historical_control"]) / "checkpoints/040000/pretrained_model"
    sources = [
        Path(__file__),
        lerobot_root() / "src/lerobot/policies/smolvla/modeling_smolvla.py",
        lerobot_root() / "src/lerobot/policies/smolvla/smolvlm_with_expert.py",
        lerobot_root() / "src/lerobot/grad_project/training/position_loss.py",
        checkpoint / "model.safetensors",
        plan_path,
    ]
    pins = {str(p): sha(p) for p in sources}
    train = select_training(plan)
    evaluation = select_evaluation(plan)
    cases = train + evaluation
    for i, c in enumerate(cases):
        c["case_id"] = i
    if any(c["episode"] in plan["excluded_episodes"] for c in train) or any(
        c["episode"] not in plan["excluded_episodes"] for c in evaluation
    ):
        raise RuntimeError("Train/probe separation changed")
    write(out / "cases.json", cases)
    manifest = {
        "checkpoint": str(checkpoint),
        "input_sha256": pins,
        "additional_updates_each": updates,
        "train_cases": len(train),
        "probe_cases": len(evaluation),
        "seed": 101030,
        "batch": 10,
        "microbatch": 1,
        "optimizer": "freshAdamW1e-6/.9/.95/wd.01/clip10 in both arms; not a resume",
        "position_lambda": 0.0012,
        "gradient_scope": "same native dense355428576 elements, token embedding frozen",
        "mode": "eval-mode differentiable inference and FM in both arms; no augmentation",
        "objective": "A nativeFM; B nativeFM+.0012*actual_final_chunk_position",
        "noise": "Fixed native generation noise per case across updates; matched FM noise/time per case/update",
        "export_model": False,
        "long_training": False,
        "limits": [
            "Four updates on ten repeatedly reused training scenes, not an efficacy experiment",
            "Probe scenes excluded from this recipe but exposed to historical parent/statistics",
            "Native denoising computation is not robot execution time",
            "Command-FK with nominal URDF, no physical block motion/contact/closed-loop feedback",
            "No proxy/velocity loss used for position supervision",
        ],
    }
    write(out / "manifest.json", manifest)
    data = LeRobotDataset(
        plan["dataset"],
        root=Path(plan["data_root"]),
        return_uint8=True,
        video_backend="torchcodec",
        delta_timestamps={"action": [i / 30 for i in range(50)]},
    )
    result_rows, training_rows = [], []
    initial = []
    began = time.monotonic()
    for mode in ["A", "B"]:
        torch.manual_seed(101030)
        torch.cuda.manual_seed_all(101030)
        policy, pre, _ = load_policy(dict(plan, parent=str(checkpoint)))
        initial.append(fingerprint(policy.named_parameters()))
        if initial[0] != initial[-1]:
            raise RuntimeError("A/B initialization differs")
        geometry = PositionLoss(plan).cuda().float()
        frozen = fingerprint((n, p) for n, p in policy.named_parameters() if not p.requires_grad)
        if mode == "A":
            case = next(c for c in train if c["task"] == "Task2" and c["color"] == "Green")
            execution_gate(policy, pre, geometry, data, case, plan, out)
        parameters = [p for p in policy.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            parameters, lr=1e-6, betas=(0.9, 0.95), weight_decay=0.01, foreach=False
        )
        evaluate(policy, pre, geometry, data, cases, plan, out, mode, 0, result_rows)
        for step in range(1, updates + 1):
            tick = time.monotonic()
            policy.eval()
            optimizer.zero_grad(set_to_none=True)
            total_fm, total_position = 0.0, 0.0
            input_digests = []
            stochastic_digests = []
            for c in train:
                batch = get_batch(data, c, pre, plan)
                input_digests.append(
                    data_fingerprint([batch[k] for k in sorted(batch) if isinstance(batch[k], torch.Tensor)])
                )
                fm_noise, times = noise_for(c["case_id"], 1, step)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    fm, _ = policy(batch, noise=fm_noise, time=times)
                (fm / len(train)).backward()
                total_fm += float(fm.detach()) / len(train)
                del fm
                native_noise, _ = noise_for(c["case_id"], 0)
                stochastic_digests.append(data_fingerprint([fm_noise, times, native_noise]))
                with torch.set_grad_enabled(mode == "B"), torch.autocast("cuda", dtype=torch.bfloat16):
                    final = native_final(policy, batch, native_noise)
                    position, _ = metrics(geometry, final, batch, c)
                if mode == "B":
                    (0.0012 * position / len(train)).backward()
                total_position += float(position.detach()) / len(train)
                del final, position, batch
            norm = float(torch.nn.utils.clip_grad_norm_(parameters, 10, error_if_nonfinite=True))
            optimizer.step()
            row = {
                "mode": mode,
                "step": step,
                "fm_loss": total_fm,
                "final_position_loss": total_position,
                "grad_norm": norm,
                "seconds": time.monotonic() - tick,
                "input_fingerprints": input_digests,
                "noise_time_fingerprints": stochastic_digests,
                "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
            }
            training_rows.append(row)
            pd.DataFrame(training_rows).to_csv(out / "training_metrics.csv", index=False)
            write(
                out / "status.json",
                {"mode": mode, "step": step, "total": updates, "elapsed": time.monotonic() - began},
            )
            logging.info(
                "%s step%d FM%.6f native_position%.6f %.2fs",
                mode,
                step,
                total_fm,
                total_position,
                row["seconds"],
            )
            evaluate(policy, pre, geometry, data, train, plan, out, mode, step, result_rows)
        evaluate(policy, pre, geometry, data, evaluation, plan, out, mode, updates, result_rows)
        if frozen != fingerprint((n, p) for n, p in policy.named_parameters() if not p.requires_grad):
            raise RuntimeError("Frozen token embedding changed")
        del policy, optimizer, geometry, parameters, pre
        gc.collect()
        torch.cuda.empty_cache()
    t = pd.DataFrame(training_rows)
    assert t[t["mode"] == "A"].input_fingerprints.tolist() == t[t["mode"] == "B"].input_fingerprints.tolist()
    assert (
        t[t["mode"] == "A"].noise_time_fingerprints.tolist()
        == t[t["mode"] == "B"].noise_time_fingerprints.tolist()
    )
    e = pd.DataFrame(result_rows)
    keys = ["partition", "source", "task", "color", "episode", "case_id"]
    start_a = e[(e["mode"] == "A") & (e.step == 0)]
    start_b = e[(e["mode"] == "B") & (e.step == 0)]
    paired = start_a.merge(start_b, on=keys, suffixes=("_A", "_B"), validate="one_to_one")
    initial_difference = float((paired.final_planar_rmse_mm_A - paired.final_planar_rmse_mm_B).abs().max())
    assert initial_difference <= 1e-5
    e.groupby(["mode", "step", "partition", "task"], as_index=False)[
        ["final_position_loss", "final_planar_rmse_mm"]
    ].mean().to_csv(out / "summary.csv", index=False)
    assert all(sha(Path(p)) == h for p, h in pins.items())
    verify_plan(plan)
    write(
        out / "validation.json",
        {
            "same_initial_model": True,
            "initial_metric_max_abs_mm": initial_difference,
            "same_input_fingerprints": True,
            "all_original_files_unchanged": True,
            "steps_each": updates,
            "source_sha256": pins,
            "elapsed_seconds": time.monotonic() - began,
            "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "physical_evaluation": False,
        },
    )
    write(out / "status.json", {"state": "complete", "steps_each": updates})
    (out / "COMPLETE").write_text(
        "Bounded implementation proof complete; no trained policy export or physical efficacy claim.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=4)
    a = parser.parse_args()
    try:
        run(a.plan.resolve(), a.output_dir.resolve(), a.updates)
    except BaseException as error:
        if a.output_dir.exists():
            write(a.output_dir / "ERROR.json", {"error": repr(error)})
        raise


if __name__ == "__main__":
    main()
