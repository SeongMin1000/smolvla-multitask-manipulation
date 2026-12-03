"""Protect paired controls, fresh starts, fixed40k and original result retention."""

import json
from pathlib import Path

import pandas as pd
import pytest

from lerobot.grad_project.training.pcgrad_seed40k import (
    CONTROL_COLUMNS,
    SEEDS,
    build_commands,
    pipeline,
    summarize_pair,
    verify_controls,
)


@pytest.mark.parametrize("seed", SEEDS)
def test_fresh_pair_stops40k_and_differs_only_in_mode_and_destination(seed):
    plan = {"parent": "575", "processor": "865_processors", "data_root": "original865"}
    commands = build_commands(plan, Path("pair"), seed)
    normalized = []
    for argv in commands.values():
        assert argv[argv.index("--steps") + 1] == "40000"
        assert argv[argv.index("--seed") + 1] == str(seed)
        assert argv[argv.index("--microbatch") + 1] == "4"
        assert "--resume" not in argv
        current = list(argv)
        current[current.index("--mode") + 1] = "MODE"
        current[current.index("--output-dir") + 1] = "DESTINATION"
        normalized.append(current)
    assert normalized[0] == normalized[1]


def test_rejects_unplanned_seed():
    with pytest.raises(ValueError, match="predeclared"):
        build_commands({}, Path("pair"), 1000)


@pytest.mark.parametrize(
    "plan", [{"seeds": [1003, 1004], "steps_each": 40001}, {"seeds": [1000, 1004], "steps_each": 40000}]
)
def test_pipeline_rejects_unapproved_budget_before_launch(tmp_path, plan):
    (tmp_path / "replication_plan.json").write_text(json.dumps(plan))
    with pytest.raises(RuntimeError, match="Unauthorized"):
        pipeline(tmp_path, tmp_path)


def paired_logs(tmp_path):
    rows = [{key: f"{key}{i}" for key in CONTROL_COLUMNS} for i in range(3)]
    for i, row in enumerate(rows):
        row.update(step=i + 1, n_task1=8, n_task2=8, lr=1e-5, projected=0)
    for mode in ["OFF", "GLOBAL"]:
        folder = tmp_path / mode
        folder.mkdir()
        pd.DataFrame(rows).to_csv(folder / "training_metrics.csv", index=False)
        (folder / "initial_probe.json").write_text(json.dumps({"probe": "same"}))
    return tmp_path


def test_matching_logs_pass_and_mismatched_inputs_stop(tmp_path):
    pair = paired_logs(tmp_path)
    assert verify_controls(pair, 3)["same_initial_parameter_probes"]
    path = pair / "GLOBAL/training_metrics.csv"
    frame = pd.read_csv(path)
    frame.loc[1, "input_fingerprint"] = "different"
    frame.to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="input_fingerprint"):
        verify_controls(pair, 3)


def test_duplicate_updates_and_off_projection_stop(tmp_path):
    pair = paired_logs(tmp_path)
    path = pair / "OFF/training_metrics.csv"
    frame = pd.read_csv(path)
    frame.loc[2, "step"] = 2
    frame.to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="updates"):
        verify_controls(pair, 3)
    frame.loc[2, "step"] = 3
    frame.loc[0, "projected"] = 1
    frame.to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="OFF unexpectedly projected"):
        verify_controls(pair, 3)


def test_reference_summary_never_writes_existing_results(tmp_path):
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    rows, colors = [], []
    for mode in ["OFF", "GLOBAL"]:
        label = f"{mode}_040000"
        for source, window in [
            ("Task1_branch", "release_last15"),
            ("Original865_Task2", "common50_before_release"),
            ("Original865_Task2", "release_last15"),
        ]:
            rows.append(
                {
                    "model": label,
                    "source": source,
                    "window": window,
                    "planar_rmse_mm": 3.0,
                    "positive_toward_mm": 2.0,
                }
            )
        colors.extend(
            {
                "model": label,
                "source": "Original865_Task2",
                "window": "common50_before_release",
                "color": color,
                "episodes": 5,
                "toward_ge10_count": 2,
                "toward_ge20_count": 1,
            }
            for color in ["Red", "Yellow", "Wood", "Green", "Blue"]
        )
    pd.DataFrame(rows).to_csv(evaluation / "summary_macro.csv", index=False)
    pd.DataFrame(colors).to_csv(evaluation / "summary_by_color.csv", index=False)
    (evaluation / "paired_vs_matched_OFF.csv").write_text("Preserve historical30k/50k results\n")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    result = summarize_pair(tmp_path, 1000, persist=False)
    assert len(result) == 2 and result[0]["task2_slotward_ge20_count"] == 5
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
