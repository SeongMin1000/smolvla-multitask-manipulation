"""Supervise the authorized575-base OFF/GLOBAL/LoRA-SP comparison, capped at50k."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.training.lora_sp_preflight import sha, write
from lerobot.grad_project.training.resource_probe import environment


def build_commands(root: Path, out: Path, old: Path, micro: int):
    manifest = old / "experiment_manifest.json"
    plan = json.loads(manifest.read_text())
    commands = {}
    for mode in ["OFF", "GLOBAL"]:
        commands[mode] = [
            sys.executable,
            "-m",
            "lerobot.grad_project.training.pcgrad_continue",
            "--mode",
            mode,
            "--policy-path",
            plan["parent"],
            "--processor-path",
            plan["processor"],
            "--data-root",
            plan["data_root"],
            "--manifest",
            str(manifest),
            "--output-dir",
            str(out / mode),
            "--steps",
            "50000",
            "--resume",
            str(old / mode / "checkpoints/010000"),
            "--microbatch",
            str(micro),
            "--workers",
            "2",
            "--seed",
            "1000",
        ]
    commands["LORASP"] = [
        sys.executable,
        "-m",
        "lerobot.grad_project.training.lora_sp_long_train",
        "--plan",
        str(manifest),
        "--output-dir",
        str(out / "LORASP"),
        "--steps",
        "50000",
        "--schedule-steps",
        "150000",
        "--warmup",
        "1500",
        "--microbatch",
        str(micro),
        "--workers",
        "2",
        "--seed",
        "1000",
        "--lr",
        "1e-4",
    ]
    return commands


def prepare(root: Path, out: Path, resource: Path, execution: str):
    decision = json.loads(resource.read_text())
    if not decision["stable_two_job_candidate"]:
        raise RuntimeError("Two-job probe did not pass with >=1536MiB spare")
    out.mkdir(parents=True, exist_ok=False)
    old = root / "outputs/train/smolvla_575base_original865_fullft_pcgrad_pair_10k_20261019"
    previous = json.loads((old / "experiment_manifest.json").read_text())
    files = list((root / "src/lerobot/grad_project/training").glob("*.py"))
    files += [root / "src/lerobot/grad_project/tools/lora_sp_long_evaluate.py"]
    source = out / "source"
    source.mkdir()
    for path in files:
        shutil.copy2(path, source / path.name)
    originals = {str(Path(previous["parent"]) / "model.safetensors"): previous["parent_sha256"]}
    for mode in ["OFF", "GLOBAL"]:
        directory = out / mode
        (directory / "checkpoints").mkdir(parents=True)
        (directory / "checkpoints/010000").symlink_to(
            (old / mode / "checkpoints/010000").resolve(), target_is_directory=True
        )
        shutil.copy2(old / mode / "training_metrics.csv", directory / "training_metrics.csv")
        for name in ["model.safetensors", "../training_state.pt"]:
            path = (old / mode / "checkpoints/010000/pretrained_model" / name).resolve()
            originals[str(path)] = sha(path)
    micro = decision["microbatch"] if execution == "parallel" else 4
    commands = build_commands(root, out, old, micro)
    manifest = previous | {
        "name": out.name,
        "status": "candidate",
        "steps_per_arm": 50000,
        "schedule_steps": 150000,
        "arms": ["OFF", "GLOBAL", "LORASP"],
        "seed": 1000,
        "save_steps": [10000, 20000, 30000, 40000, 50000],
        "microbatch": micro,
        "execution": execution,
        "workers": 2,
        "old_experiment": str(old),
        "resource_probe": str(resource),
        "source_sha256": {str(p): sha(p) for p in files},
        "original_files_sha256": originals,
        "commands": commands,
        "stop_limit": 50000,
        "normalizer": "Same original865 processors in all three arms",
        "execution_transition": "OFF/GLOBAL steps1..10000 used micro4/workers4; continuation uses the same chosen micro/workers in both arms. Effective batch16, sample/augmentation/FM RNG/LR are preserved.",
        "lora_sp_recipe": "Fresh575 start; shared rank128/alpha256/eta0.9 paper-rule; AdamW1e-4->1e-5,1500warmup,150k cosine horizon; frozen base; no PCGrad/RWFM/later127 data.",
        "concurrency": "Sequential if measured throughput is better; parallel mode allows at most one fullFT arm plus LoRA-SP, never two fullFT jobs together.",
        "limits": [
            "Single training seed; no physical rollout or unseen-data claim.",
            "LoRA-SP differs from fullFT in trainable parameters/LR/auxiliary; no ordinary-LoRA control.",
            "No automatic training beyond50000 steps.",
        ],
    }
    write(out / "experiment_manifest.json", manifest)
    evaluation = {"BASE575": {"path": previous["parent"], "kind": "standard", "step": 0}}
    for label in ["OFF", "GLOBAL", "LORASP"]:
        for step in [30000, 50000]:
            evaluation[f"{label}_{step:06d}"] = {
                "path": str(out / label / "checkpoints" / f"{step:06d}" / "pretrained_model"),
                "kind": "lora_sp" if label == "LORASP" else "standard",
                "step": step,
            }
    write(out / "evaluation_cases.json", evaluation)


def controls(out: Path):
    frames = {key: pd.read_csv(out / key / "training_metrics.csv") for key in ["OFF", "GLOBAL", "LORASP"]}
    a, b = frames["OFF"], frames["GLOBAL"]
    for key in [
        "step",
        "n_task1",
        "n_task2",
        "lr",
        "batch_fingerprint",
        "input_fingerprint",
        "fm_fingerprint",
    ]:
        if not a[key].equals(b[key]):
            raise RuntimeError(f"OFF/ON control mismatch:{key}")
    if len(a) != 50000 or len(frames["LORASP"]) != 50000:
        raise RuntimeError("An arm did not complete exactly50000 updates")
    for key in ["step", "batch_fingerprint", "input_fingerprint", "fm_fingerprint"]:
        if not a[key].equals(frames["LORASP"][key]):
            raise RuntimeError(f"FullFT/LoRA-SP data control mismatch:{key}")
    if int(a.projected.sum()) != 0:
        raise RuntimeError("OFF unexpectedly projected")
    write(
        out / "matched_controls.json",
        {
            "same_batches_augmented_inputs_fm_noise_time": True,
            "same_off_on_lr": True,
            "steps_each": 50000,
            "on_projection_count": int(b.projected.sum()),
        },
    )


def pipeline(root: Path, out: Path):
    manifest = json.loads((out / "experiment_manifest.json").read_text())
    for path, digest in manifest["source_sha256"].items():
        if sha(Path(path)) != digest:
            raise RuntimeError(f"Frozen source changed:{path}")
    env = environment(root)
    active, handles, done = {}, {}, []

    def launch(label):
        handle = (out / f"{label}_console.log").open("w")
        handles[label] = handle
        active[label] = subprocess.Popen(
            manifest["commands"][label],
            cwd=root,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )

    try:
        launch("OFF")
        if manifest["execution"] == "parallel":
            launch("LORASP")
        while active:
            for label, process in list(active.items()):
                if process.poll() is None:
                    continue
                if process.returncode != 0 or not (out / label / "COMPLETE").exists():
                    raise RuntimeError(
                        f"{label} failed with code{process.returncode}; preserved checkpoints/logs"
                    )
                done.append(label)
                del active[label]
            if "OFF" in done and "GLOBAL" not in done and "GLOBAL" not in active:
                launch("GLOBAL")
            if (
                manifest["execution"] == "sequential"
                and "GLOBAL" in done
                and "LORASP" not in done
                and "LORASP" not in active
            ):
                launch("LORASP")
            write(
                out / "pipeline_status.json",
                {
                    "state": "training",
                    "pid": os.getpid(),
                    "active": {k: p.pid for k, p in active.items()},
                    "completed": done,
                    "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "stop_limit": 50000,
                },
            )
            if active:
                time.sleep(10)
        controls(out)
        for path, digest in manifest["original_files_sha256"].items():
            if sha(Path(path)) != digest:
                raise RuntimeError(f"Original file changed:{path}")
        write(out / "pipeline_status.json", {"state": "fixed_fk_evaluation", "completed": done})
        argv = [
            sys.executable,
            "-m",
            "lerobot.grad_project.tools.lora_sp_long_evaluate",
            "--experiment",
            str(out),
            "--case-plan",
            str(out / "evaluation_cases.json"),
            "--output-dir",
            str(out / "evaluation"),
        ]
        with (out / "evaluation_console.log").open("w") as stream:
            subprocess.run(argv, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        write(out / "pipeline_status.json", {"state": "complete", "completed": done, "stop_limit": 50000})
        (out / "COMPLETE").write_text(
            "Three authorized50k arms, matched controls and fixed command-FK evaluation complete.\n"
        )
    except BaseException as error:
        write(
            out / "pipeline_status.json",
            {
                "state": "failed",
                "error": repr(error),
                "completed": done,
                "active": {k: p.pid for k, p in active.items()},
            },
        )
        raise
    finally:
        for process in active.values():
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        for handle in handles.values():
            handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resource-result", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--execution", choices=["sequential", "parallel"], default="sequential")
    args = parser.parse_args()
    root, out = lerobot_root(), args.output_dir.resolve()
    if args.prepare:
        if args.resource_result is None:
            parser.error("Preparation requires the measured resource result")
        prepare(root, out, args.resource_result.resolve(), args.execution)
    else:
        pipeline(root, out)


if __name__ == "__main__":
    main()
