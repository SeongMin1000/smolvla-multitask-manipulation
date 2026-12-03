"""Two fresh, sequential40k OFF/PCGrad seed pairs and locked command-FK evaluation.

Uses the unchanged historical trainer; no LoRA, uploads, robot or automatic retry.
"""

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

STEPS = 40000
SEEDS = (1003, 1004)
MODES = ("OFF", "GLOBAL")
CONTROL_COLUMNS = (
    "step",
    "n_task1",
    "n_task2",
    "lr",
    "batch_fingerprint",
    "input_fingerprint",
    "fm_fingerprint",
)


def build_commands(plan: dict, pair: Path, seed: int) -> dict:
    if seed not in SEEDS:
        raise ValueError("Only the two predeclared fresh seeds are authorized")
    return {
        mode: [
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
            str(pair / "experiment_manifest.json"),
            "--output-dir",
            str(pair / mode),
            "--steps",
            str(STEPS),
            "--microbatch",
            "4",
            "--workers",
            "2",
            "--seed",
            str(seed),
        ]
        for mode in MODES
    }


def verify_controls(pair: Path, expected_steps: int) -> dict:
    frames = {mode: pd.read_csv(pair / mode / "training_metrics.csv") for mode in MODES}
    a, b = frames["OFF"], frames["GLOBAL"]
    if a.step.tolist() != list(range(1, expected_steps + 1)) or len(b) != expected_steps:
        raise RuntimeError("Missing, duplicated or unauthorized updates")
    for key in CONTROL_COLUMNS:
        if not a[key].equals(b[key]):
            raise RuntimeError(f"OFF/ON control mismatch: {key}")
    if int(a.projected.sum()) != 0:
        raise RuntimeError("OFF unexpectedly projected")
    if json.loads((pair / "OFF/initial_probe.json").read_text()) != json.loads(
        (pair / "GLOBAL/initial_probe.json").read_text()
    ):
        raise RuntimeError("Initial model probes differ")
    result = {
        "steps_each": expected_steps,
        "same_batches_augmented_inputs_fm_noise_time_lr": True,
        "same_initial_parameter_probes": True,
        "on_projection_count": int(b.projected.sum()),
    }
    write(pair / "matched_controls.json", result)
    return result


def prepare(root: Path, out: Path):
    reference = root / "outputs/train/smolvla_575base_original865_three_methods_50k_20261022"
    previous = json.loads((reference / "experiment_manifest.json").read_text())
    if shutil.disk_usage(out.parent).free < 150 * 1024**3:
        raise RuntimeError("Need150GiB free for four runs with retained checkpoints")
    if sha(Path(previous["parent"]) / "model.safetensors") != previous["parent_sha256"]:
        raise RuntimeError("Parent575 weight hash changed")
    if len(previous["excluded_episodes"]) != 56:
        raise RuntimeError("Locked evaluation split changed")
    for path, digest in previous["source_sha256"].items():
        if sha(Path(path)) != digest:
            raise RuntimeError(f"Reference recipe source changed: {path}")
    out.mkdir(parents=True, exist_ok=False)
    files = [Path(p) for p in previous["source_sha256"]] + [Path(__file__)]
    files += [
        root / "project/scripts/tools/evaluate_smolvla_descent.py",
        root / "project/scripts/tools/analyze_smolvla_gradient_conflict.py",
        root / "project/scripts/tools/analyze_smolvla_descent_slot_direction.py",
    ]
    snapshots = out / "source"
    for path in files:
        saved = snapshots / path.relative_to(root)
        saved.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, saved)
    pairs = {}
    for seed in SEEDS:
        pair = out / f"seed{seed}"
        pair.mkdir()
        plan = {
            key: previous[key]
            for key in [
                "parent",
                "parent_sha256",
                "processor",
                "dataset",
                "data_root",
                "data_revision",
                "excluded_episodes",
                "training_episodes",
                "old_experiment",
            ]
        }
        plan.update(seed=seed, steps_per_arm=STEPS, schedule_steps=150000, microbatch=4, workers=2)
        write(pair / "experiment_manifest.json", plan)
        commands = build_commands(plan, pair, seed)
        cases = {"BASE575": {"path": plan["parent"], "kind": "standard", "step": 0}}
        for mode in MODES:
            cases[f"{mode}_{STEPS:06d}"] = {
                "path": str(pair / mode / f"checkpoints/{STEPS:06d}/pretrained_model"),
                "kind": "standard",
                "step": STEPS,
            }
        write(pair / "evaluation_cases.json", cases)
        pairs[str(seed)] = {"commands": commands, "directory": str(pair)}
    write(
        out / "replication_plan.json",
        {
            "reference_experiment": str(reference),
            "seeds": list(SEEDS),
            "steps_each": STEPS,
            "pairs": pairs,
            "source_sha256": {str(path): sha(path) for path in files},
            "input_sha256": {
                str(path): sha(path)
                for path in [
                    *(
                        out / f"seed{seed}/{name}"
                        for seed in SEEDS
                        for name in ["experiment_manifest.json", "evaluation_cases.json"]
                    ),
                    Path(previous["data_root"]) / "meta/info.json",
                    Path(previous["data_root"]) / "meta/episodes/chunk-000/file-000.parquet",
                    Path(previous["processor"]) / "config.json",
                    *(Path(previous["processor"]).glob("policy_*processor*")),
                ]
                if path.is_file()
            },
            "parent": previous["parent"],
            "parent_sha256": previous["parent_sha256"],
            "primary_endpoint": "Fixed40000; no favorable-checkpoint selection",
            "primary_metrics": [
                "Task1 release_last15 planar_rmse_mm",
                "Original865_Task2 common50_before_release positive_toward_mm",
                "Original865_Task2 release_last15 positive_toward_mm",
                "Original865_Task2 common50 slotward>=10/20mm episode counts",
            ],
            "joint_rule": "All five no worse than same-seed OFF and at least one lower; descriptive only",
            "schedule": "Preserve150k LR horizon/1500warmup/1e-5 to1e-6; stop40000",
            "execution": "One GPU job at a time; fail stops queue; no automatic retry or extension",
            "limits": [
                "Independent training seeds on reused recorded evaluation scenes; not unseen validation",
                "Parent575 Clean exposure and865 normalizer statistics exposure",
                "40k was selected exploratorily on seed1000;1003/1004 are fresh replication seeds",
                "No physical, closed-loop, block-motion or async queue evaluation",
            ],
        },
    )
    write(out / "pipeline_status.json", {"state": "prepared", "steps_each": STEPS, "seeds": list(SEEDS)})


def summarize_pair(
    pair: Path, seed: int, *, persist: bool = True, evaluation_name: str = "evaluation"
) -> list[dict]:
    evaluation = pair / evaluation_name
    macro = pd.read_csv(evaluation / "summary_macro.csv")
    colors = pd.read_csv(evaluation / "summary_by_color.csv")
    rows = []
    for mode in MODES:
        label = f"{mode}_{STEPS:06d}"

        def pick(source, window, label=label):
            part = macro[(macro.model == label) & (macro.source == source) & (macro.window == window)]
            if len(part) != 1:
                raise RuntimeError("Missing or ambiguous endpoint")
            return part.iloc[0]

        task1 = pick("Task1_branch", "release_last15")
        task2 = pick("Original865_Task2", "common50_before_release")
        release = pick("Original865_Task2", "release_last15")
        tail = colors[
            (colors.model == label)
            & (colors.source == "Original865_Task2")
            & (colors.window == "common50_before_release")
        ]
        if len(tail) != 5 or tail.episodes.sum() != 25:
            raise RuntimeError("Wrong episode/color cohort")
        rows.append(
            {
                "seed": seed,
                "mode": mode,
                "task1_planar_release15_mm": task1.planar_rmse_mm,
                "task1_centerward_release15_mm": task1.positive_toward_mm,
                "task2_slotward50_mm": task2.positive_toward_mm,
                "task2_slotward_release15_mm": release.positive_toward_mm,
                "task2_planar50_mm": task2.planar_rmse_mm,
                "task2_slotward_ge10_count": int(tail.toward_ge10_count.sum()),
                "task2_slotward_ge20_count": int(tail.toward_ge20_count.sum()),
            }
        )
    if not persist:
        return rows
    frame = pd.DataFrame(rows)
    frame.to_csv(pair / "required_endpoints_40k.csv", index=False)
    control = macro[macro.model == "OFF_040000"].drop(columns="model")
    paired = macro[macro.model == "GLOBAL_040000"].merge(
        control, on=["source", "task", "protocol", "window"], suffixes=("", "_off"), validate="one_to_one"
    )
    for metric in macro.columns[5:]:
        paired[metric + "_delta_vs_off"] = paired[metric] - paired[metric + "_off"]
    paired.to_csv(evaluation / "paired_vs_matched_OFF.csv", index=False)
    return rows


def aggregate(out: Path, plan: dict):
    rows = summarize_pair(
        Path(plan["reference_experiment"]), 1000, persist=False, evaluation_name="evaluation_20k_50k_curve"
    )
    for seed in SEEDS:
        rows.extend(summarize_pair(out / f"seed{seed}", seed))
    frame = pd.DataFrame(rows)
    comparison = out / "comparison"
    comparison.mkdir()
    frame.to_csv(comparison / "required_endpoints_40k.csv", index=False)
    metrics = list(frame.columns[2:])
    effects = []
    for seed, part in frame.groupby("seed"):
        current = part.set_index("mode")
        effects.append(
            {"seed": seed}
            | {metric: current.loc["GLOBAL", metric] - current.loc["OFF", metric] for metric in metrics}
        )
    paired = pd.DataFrame(effects)
    paired.to_csv(comparison / "paired_effects_per_seed.csv", index=False)
    primary = [
        "task1_planar_release15_mm",
        "task2_slotward50_mm",
        "task2_slotward_release15_mm",
        "task2_slotward_ge10_count",
        "task2_slotward_ge20_count",
    ]
    joint = paired[["seed"]].copy()
    joint["joint_improvement"] = (paired[primary] <= 1e-9).all(axis=1) & (paired[primary] < -1e-9).any(axis=1)
    joint.to_csv(comparison / "joint_results_per_seed.csv", index=False)
    summary = frame.groupby("mode")[metrics].agg(["mean", "std"])
    summary.to_csv(comparison / "three_seed_mean_sd.csv")
    fresh = paired[paired.seed.isin(SEEDS)]
    pd.DataFrame(
        [
            {
                "metric": metric,
                "mean_paired_delta": fresh[metric].mean(),
                "sample_sd": fresh[metric].std(),
                "fresh_seeds_improved": int((fresh[metric] < 0).sum()),
                "seeds": len(fresh),
            }
            for metric in metrics
        ]
    ).to_csv(comparison / "fresh_seed_confirmation.csv", index=False)
    write(
        comparison / "conclusion.json",
        {
            "state": "complete",
            "training_seeds": [1000, *SEEDS],
            "fresh_replication_seeds": list(SEEDS),
            "endpoint": STEPS,
            "fresh_seeds_meeting_joint_rule": int(joint[joint.seed.isin(SEEDS)].joint_improvement.sum()),
            "physical_evaluation": False,
            "interpretation": "Report paired effects for every seed/metric; do not call no significance equivalence",
            "limits": plan["limits"],
        },
    )


def pipeline(root: Path, out: Path):
    plan = json.loads((out / "replication_plan.json").read_text())
    if plan["seeds"] != list(SEEDS) or plan["steps_each"] != STEPS:
        raise RuntimeError("Unauthorized seed or step budget")
    for seed in SEEDS:
        pair = out / f"seed{seed}"
        recipe = json.loads((pair / "experiment_manifest.json").read_text())
        if plan["pairs"][str(seed)]["commands"] != build_commands(recipe, pair, seed):
            raise RuntimeError("Stored commands differ from fixed40k fresh-start recipe")
    env = environment(root)
    completed = []
    active = None

    def stage(label, argv):
        nonlocal active
        for path, digest in (plan["source_sha256"] | plan["input_sha256"]).items():
            if sha(Path(path)) != digest:
                raise RuntimeError(f"Frozen source changed: {path}")
        if shutil.disk_usage(out).free < 30 * 1024**3:
            raise RuntimeError("Less than30GiB free; stopping without deleting checkpoints")
        with (out / f"{label}_console.log").open("x") as stream:
            active = subprocess.Popen(argv, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
            write(out / f"{label}_command.json", {"argv": argv, "pid": active.pid})
            while active.poll() is None:
                write(
                    out / "pipeline_status.json",
                    {
                        "state": "running",
                        "stage": label,
                        "child_pid": active.pid,
                        "supervisor_pid": os.getpid(),
                        "completed": completed,
                        "stop_limit": STEPS,
                        "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    },
                )
                time.sleep(10)
            if active.returncode != 0:
                raise RuntimeError(f"Stage{label} failed with code{active.returncode}")
            completed.append(label)
            active = None

    try:
        # Small real-data checks do not contribute to any main run's optimizer or40000 budget.
        smoke = out / "preflight"
        smoke.mkdir()
        commands = plan["pairs"][str(SEEDS[0])]["commands"]
        for mode in MODES:
            argv = list(commands[mode])
            argv[argv.index("--steps") + 1] = "12"
            argv[argv.index("--output-dir") + 1] = str(smoke / mode)
            argv.extend(["--smoke", "--profile"])
            stage(f"smoke_{mode}", argv)
        verify_controls(smoke, 12)
        for seed in SEEDS:
            pair = out / f"seed{seed}"
            for mode in MODES:
                stage(f"seed{seed}_{mode}", plan["pairs"][str(seed)]["commands"][mode])
                if not (pair / mode / "COMPLETE").exists():
                    raise RuntimeError("Trainer exited without completion marker")
            verify_controls(pair, STEPS)
            stage(
                f"seed{seed}_evaluation",
                [
                    sys.executable,
                    "-m",
                    "lerobot.grad_project.tools.lora_sp_long_evaluate",
                    "--experiment",
                    str(pair),
                    "--case-plan",
                    str(pair / "evaluation_cases.json"),
                    "--output-dir",
                    str(pair / "evaluation"),
                ],
            )
            validation = json.loads((pair / "evaluation/validation.json").read_text())
            if not validation["all_weights_unchanged"] or validation["contexts_per_model"] != 1515:
                raise RuntimeError("Frozen evaluation validation failed")
            summarize_pair(pair, seed)
        if sha(Path(plan["parent"]) / "model.safetensors") != plan["parent_sha256"]:
            raise RuntimeError("Original575 weights changed")
        aggregate(out, plan)
        write(
            out / "pipeline_status.json", {"state": "complete", "completed": completed, "stop_limit": STEPS}
        )
        (out / "COMPLETE").write_text("Both fresh seed pairs completed40000 steps and locked evaluations.\n")
    except BaseException as error:
        write(out / "pipeline_status.json", {"state": "failed", "error": repr(error), "completed": completed})
        raise
    finally:
        if active is not None and active.poll() is None:
            active.terminate()
            try:
                active.wait(timeout=20)
            except subprocess.TimeoutExpired:
                active.kill()
                active.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    root, out = lerobot_root(), args.output_dir.resolve()
    if args.prepare:
        prepare(root, out)
    else:
        pipeline(root, out)


if __name__ == "__main__":
    main()
