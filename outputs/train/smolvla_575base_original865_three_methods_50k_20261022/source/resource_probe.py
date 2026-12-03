"""Measure two authorized training jobs together; never touches original outputs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.training.lora_sp_preflight import write


def environment(root: Path):
    env = os.environ.copy()
    env.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        WANDB_MODE="disabled",
        PYTHONPATH=str(root / "src"),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        TMPDIR="/tmp",
        OMP_NUM_THREADS="4",
    )
    return env


def commands(root: Path, output: Path, micro: int, updates: int = 40):
    original = root / "outputs/train/smolvla_575base_original865_fullft_pcgrad_pair_10k_20261019"
    manifest = original / "experiment_manifest.json"
    plan = json.loads(manifest.read_text())
    common = [sys.executable, "-m"]
    return {
        "OFF": common
        + [
            "lerobot.grad_project.training.pcgrad_continue",
            "--mode",
            "OFF",
            "--policy-path",
            plan["parent"],
            "--processor-path",
            plan["processor"],
            "--data-root",
            plan["data_root"],
            "--manifest",
            str(manifest),
            "--output-dir",
            str(output / "OFF"),
            "--steps",
            str(10000 + updates),
            "--resume",
            str(original / "OFF/checkpoints/010000"),
            "--microbatch",
            str(micro),
            "--workers",
            "2",
            "--seed",
            "1000",
            "--profile",
        ],
        "LORASP": common
        + [
            "lerobot.grad_project.training.lora_sp_long_train",
            "--plan",
            str(manifest),
            "--output-dir",
            str(output / "LORASP"),
            "--steps",
            str(updates),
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
            "--profile",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--microbatch", type=int, choices=[1, 2, 4], required=True)
    parser.add_argument("--single", choices=["OFF", "LORASP"])
    args = parser.parse_args()
    root, out = lerobot_root(), args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    argv = commands(root, out, args.microbatch)
    if args.single:
        argv = {args.single: argv[args.single]}
    write(out / "commands.json", argv)
    processes, logs, samples = {}, [], []
    began = time.monotonic()
    failed = None
    try:
        for label, command in argv.items():
            log = (out / f"{label}_console.log").open("w")
            logs.append(log)
            processes[label] = subprocess.Popen(
                command,
                cwd=root,
                env=environment(root),
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
        while True:
            codes = {key: p.poll() for key, p in processes.items()}
            reading = (
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used,memory.free,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                )
                .strip()
                .split(",")
            )
            process_memory = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                text=True,
            )
            sample = {
                "seconds": time.monotonic() - began,
                "used_mib": int(reading[0]),
                "free_mib": int(reading[1]),
                "utilization": int(reading[2]),
                "codes": codes,
                "process_memory": process_memory.strip(),
            }
            samples.append(sample)
            write(out / "status.json", sample | {"pids": {k: p.pid for k, p in processes.items()}})
            if any(code is not None and code != 0 for code in codes.values()):
                failed = "A disposable training probe failed; inspect its console log"
                break
            if all(code == 0 for code in codes.values()):
                break
            if time.monotonic() - began > 420:
                failed = "Probe exceeded420 seconds"
                break
            time.sleep(2)
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        for log in logs:
            log.close()
    write(out / "samples.json", samples)
    success = failed is None and all(p.returncode == 0 for p in processes.values())
    profiles = {
        key: json.loads((out / key / "memory_profile.json").read_text())
        for key in processes
        if (out / key / "memory_profile.json").exists()
    }
    result = {
        "success": success,
        "microbatch": args.microbatch,
        "effective_batch": 16,
        "peak_device_used_mib": max(s["used_mib"] for s in samples),
        "min_device_free_mib": min(s["free_mib"] for s in samples),
        "stable_two_job_candidate": success and min(s["free_mib"] for s in samples) >= 1536,
        "returncodes": {k: p.returncode for k, p in processes.items()},
        "profiles": profiles,
        "failure": failed,
        "original_checkpoints_modified": False,
        "note": "Disposable40-update real-data probes, not efficacy training. No model checkpoint written.",
        "single": args.single,
    }
    write(out / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
