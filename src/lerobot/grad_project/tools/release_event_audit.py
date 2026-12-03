"""Read-only cached Task2 forecast audit, retaining demonstration and predicted event clocks.

Every line is a forecast from a recorded scene, never a stitched physical rollout.
Opening is a gripper command threshold (0..100 units), not measured block release.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lerobot.grad_project.inference.tfcag_experiment import source_parts
from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.training.lora_sp_preflight import sha, write

COLORS = ["Red", "Yellow", "Wood", "Green", "Blue"]
SOURCES = ["clean", "Original865_Task2", "Task2_later_branch"]
MODELS = ["BASE575", "BASE865"]


def opening_event(gripper, threshold=35, persist=3):
    """First sustained opening after sustained below-threshold commands; never impute missing."""
    g = np.asarray(gripper, dtype=float)
    if g.ndim != 1 or len(g) < persist or persist < 1 or not np.isfinite(g).all():
        raise ValueError("Invalid command sequence")
    high = np.convolve((g >= threshold).astype(int), np.ones(persist, int), "valid") == persist
    low = np.convolve((g < threshold).astype(int), np.ones(persist, int), "valid") == persist
    if high[0]:
        return "already_open", None
    for index in np.flatnonzero(high):
        if np.any(low[: max(0, index - persist + 1)]):
            return "opening", int(index)
    return "no_confirmed_opening", None


def position_metrics(point, target, direction, normal):
    error = np.asarray(point) - target
    height = float(error @ normal)
    planar = error - height * normal
    signed = float(planar @ direction) if np.isfinite(direction).all() else np.nan
    return {
        "planar_mm": float(np.linalg.norm(planar) * 1000),
        "height_mm": height * 1000,
        "signed_slot_mm": signed * 1000,
        "positive_slot_mm": max(0.0, signed * 1000) if np.isfinite(signed) else np.nan,
    }


def equal_segment_summary(frame, metrics, extra=()):
    """Average anchors/noise within each recording+color before equal block/color means."""
    keys = ["precision", "model", "source", "protocol", "threshold", *extra]
    segment = frame.groupby(keys + ["color", "episode"], as_index=False, dropna=False)[metrics].mean()
    colors = segment.groupby(keys + ["color"], as_index=False, dropna=False)[metrics].mean()
    macro = colors.groupby(keys, as_index=False, dropna=False)[metrics].mean()
    return segment, colors, macro


def summarize(rows, out):
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "context_scores.csv", index=False)
    metrics = [c for c in frame if c.startswith(("fixed_", "own_", "last_", "legacy_"))]
    metrics += ["opening_observed", "already_open", "opening_delay_frames", "slot_separation_mm"]
    seg, colors, macro = equal_segment_summary(frame, metrics, extra=("anchor_band",))
    seg.to_csv(out / "segment_scores.csv", index=False)
    colors.to_csv(out / "by_color.csv", index=False)
    macro.to_csv(out / "macro.csv", index=False)
    # Event-location averages require explicit denominators and common-event paired contexts.
    coverage_keys = ["precision", "model", "source", "protocol", "anchor_band", "threshold", "color"]
    coverage = frame.groupby(coverage_keys, as_index=False).agg(
        contexts=("context", "size"),
        opening_contexts=("opening_observed", "sum"),
        already_open_contexts=("already_open", "sum"),
        recording_episodes=("episode", "nunique"),
    )
    coverage.to_csv(out / "event_coverage.csv", index=False)
    join = ["precision", "source", "protocol", "anchor_band", "threshold", "color", "episode", "context"]
    a = frame[frame.model == "BASE575"]
    b = frame[frame.model == "BASE865"]
    pair = b.merge(a, on=join, suffixes=("_865", "_575"), validate="one_to_one")
    pair = pair[(pair.opening_observed_865 == 1) & (pair.opening_observed_575 == 1)].copy()
    for metric in ["own_planar_mm", "own_positive_slot_mm", "own_signed_slot_mm", "own_height_mm"]:
        pair[metric + "_delta865_minus575"] = pair[metric + "_865"] - pair[metric + "_575"]
    pair.to_csv(out / "common_opening_context_pairs.csv", index=False)
    if len(pair):
        pair["model"] = "865minus575_common_opening"
        names = [c for c in pair if c.endswith("_delta865_minus575")]
        _, pc, pm = equal_segment_summary(pair, names, extra=("anchor_band",))
        pc.to_csv(out / "common_opening_by_color.csv", index=False)
        pm.to_csv(out / "common_opening_macro.csv", index=False)
    release = frame[(frame.protocol == "release_chunk") & (frame.threshold == 35)]
    tail_rows = []
    for key, part in release.groupby(["precision", "model", "source", "color", "episode"]):
        row = dict(zip(["precision", "model", "source", "color", "episode"], key, strict=True))
        row["opening_noise_draws"] = int(part.opening_observed.sum())
        for met in ["fixed_planar_mm", "fixed_positive_slot_mm", "own_planar_mm", "own_positive_slot_mm"]:
            vals = part[met].dropna()
            row[met + "_max"] = float(vals.max()) if len(vals) else np.nan
            for t in [10, 20]:
                row[met + f"_ge{t}"] = int((vals >= t).any()) if len(vals) else np.nan
        tail_rows.append(row)
    pd.DataFrame(tail_rows).to_csv(out / "release_event_tails.csv", index=False)
    return frame


def plot_all(traces, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    plotdir = out / "plots"
    plotdir.mkdir()
    with PdfPages(out / "all_release_trajectories_cm.pdf") as pdf:
        for band, source, color in [
            (b, s, c) for b in ["release_chunk", "near_release_last15"] for s in SOURCES for c in COLORS
        ]:
            current = [
                t for t in traces if t["source"] == source and t["color"] == color and t["band"] == band
            ]
            cases = sorted({t["episode"] for t in current})
            fig, axes = plt.subplots(len(cases), 4, figsize=(16, 3.1 * len(cases)), squeeze=False)
            for row, episode in enumerate(cases):
                entries = [t for t in current if t["episode"] == episode]
                # Show the earliest available anchor inside the preregistered last15 band.
                first = min(t["anchor"] for t in entries)
                entries = [t for t in entries if t["anchor"] == first]
                truth = entries[0]
                gt = truth["gt_xyz"] - truth["target"]
                axis, cross, normal = truth["axis"], truth["cross"], truth["normal"]
                ax, grip_ax, direction_ax, height_ax = axes[row]
                ax.plot(gt @ axis * 100, gt @ cross * 100, "k--", label="demo")
                ax.scatter([0], [0], marker="*", s=80, color="k", label="demo opening target")
                ax.scatter(
                    [truth["separation"] * 100],
                    [0],
                    marker="s",
                    facecolors="none",
                    edgecolors="gray",
                    label="Task1 slot",
                )
                seconds = np.arange(50) / 30
                grip_ax.plot(np.arange(len(truth["gt_grip"])) / 30, truth["gt_grip"], "k--", label="demo")
                direction_ax.plot(np.arange(len(gt)) / 30, gt @ axis * 100, "k--", label="demo")
                height_ax.plot(np.arange(len(gt)) / 30, gt @ normal * 100, "k--", label="demo")
                for entry in entries:
                    name = entry["model"]
                    style = "tab:blue" if name == "BASE575" else "tab:orange"
                    xyz = entry["xyz"] - entry["target"]
                    ax.plot(xyz @ axis * 100, xyz @ cross * 100, color=style, label=name)
                    grip_ax.plot(seconds, entry["grip"], color=style, label=name)
                    direction_ax.plot(seconds, xyz @ axis * 100, color=style, label=name)
                    height_ax.plot(seconds, xyz @ normal * 100, color=style, label=name)
                    if entry["event"] is not None:
                        j = entry["event"]
                        ax.scatter([xyz[j] @ axis * 100], [xyz[j] @ cross * 100], marker="o", color=style)
                        for aa in [grip_ax, direction_ax, height_ax]:
                            aa.axvline(j / 30, color=style, alpha=0.4)
                    else:
                        grip_ax.plot([], [], color=style, label=name + " NO opening within50")
                grip_ax.axhline(35, color="gray", linestyle=":")
                for aa in [grip_ax, direction_ax, height_ax]:
                    aa.axvline(truth["gt_event"] / 30, color="black", linestyle=":")
                    aa.set_xlabel("Forecast seconds from recorded observation")
                ax.set_xlabel("Along Task1 slot direction (cm)")
                ax.set_ylabel("Cross-slot direction (cm)")
                ax.set_aspect("equal", adjustable="datalim")
                grip_ax.set_ylabel("Gripper command (0..100 units)")
                direction_ax.set_ylabel("Signed position toward Task1 slot (cm)")
                height_ax.set_ylabel("Height relative to demo opening target (cm)")
                ax.set_title(f"Recording episode{episode}; noise draw0")
                for aa in axes[row]:
                    aa.grid(alpha=0.2)
                    aa.legend(fontsize=6)
            fig.suptitle(
                f"Task2 {source} / {color} / {band}: native cached forecasts, no feedback or contact\nDots/colored lines: predicted command opening35x3; dotted black: demonstration opening"
            )
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            fig.savefig(plotdir / f"{band}_{source}_{color}.png", dpi=130)
            pdf.savefig(fig)
            plt.close(fig)


def run(out):
    root = lerobot_root()
    sys.path.insert(0, str(root / "project/scripts/tools"))
    from analyze_smolvla_descent_slot_direction import URDFFK

    cached = root / "var/research/task_prompt_conditioning_20261019"
    manifest = json.loads((cached / "manifest.json").read_text())
    # Explicit original frozen scene/data manifest; active hardware profile is not used.
    eval_manifest = root / "outputs/train/smolvla_position_late_pilot_20261029/evaluation/manifest.json"
    roots = {k: Path(v) for k, v in json.loads(eval_manifest.read_text())["roots"].items()}
    groups = {k: [c for c in cs if c["task"] == "Task2"] for k, cs in manifest["groups"].items()}
    actions = source_parts(roots, groups)
    geometry = root / "outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation"
    geo = json.loads((geometry / "validation.json").read_text())
    fk = URDFFK(geo["urdf"])
    fk.validate()
    normal = np.asarray(geo["table_plane_normal"])
    slots = {
        (r.source, r.color): np.array([r.x_m, r.y_m, r.z_m])
        for r in pd.read_csv(geometry / "task1_slot_references.csv").itertuples()
        if r.tcp_local_z_offset_m == 0
    }
    input_paths = [
        Path(__file__),
        cached / "manifest.json",
        eval_manifest,
        geometry / "validation.json",
        geometry / "task1_slot_references.csv",
        Path(geo["urdf"]),
        root / "project/scripts/tools/analyze_smolvla_descent_slot_direction.py",
    ]
    input_paths += [cached / f"{p}_{m}_Task2_actions.npz" for p in ["native", "fp32_bf16"] for m in MODELS]
    hashes = {str(p): sha(p) for p in input_paths}
    out.mkdir(parents=True, exist_ok=False)
    rows, traces, raw_traces = [], [], []
    gt_checks = []
    for precision in ["native", "fp32_bf16"]:
        for model in MODELS:
            with np.load(cached / f"{precision}_{model}_Task2_actions.npz") as forecasts:
                for group, all_contexts in manifest["groups"].items():
                    group_predictions = forecasts[group]
                    for i, c in enumerate(all_contexts):
                        if c["task"] != "Task2":
                            continue
                        pred = group_predictions[i].astype(np.float64)
                        if pred.shape != (50, 6) or not np.isfinite(pred).all():
                            raise RuntimeError("Invalid physical-command forecast")
                        truth = actions[c["dataset"], c["episode"]]
                        frame, release = c["frame"], c["release_frame"]
                        target = fk.points(truth[release])
                        xyz = fk.points(pred)
                        gt_command = truth[frame : frame + 50]
                        gt_xyz = fk.points(gt_command)
                        raw_axis = slots["clean" if c["source"] == "clean" else "branch", c["color"]] - target
                        raw_axis -= (raw_axis @ normal) * normal
                        separation = np.linalg.norm(raw_axis)
                        axis = raw_axis / separation if separation > 0.005 else np.full(3, np.nan)
                        cross = np.cross(normal, axis)
                        fixed = release - frame
                        before = min(50, len(gt_command), fixed + 1)
                        errors = xyz[:before] - gt_xyz[:before]
                        errors = errors - (errors @ normal)[:, None] * normal
                        legacy_rmse = float(np.sqrt(np.square(errors).sum(1).mean()) * 1000)
                        legacy_positive = float(np.maximum(errors @ axis, 0).mean() * 1000)
                        for threshold in [25, 35, 45]:
                            status, event = opening_event(pred[:, 5], threshold)
                            own = (
                                position_metrics(xyz[event], target, axis, normal)
                                if event is not None
                                else dict.fromkeys(
                                    ["planar_mm", "height_mm", "signed_slot_mm", "positive_slot_mm"], np.nan
                                )
                            )
                            fixed_metrics = (
                                position_metrics(xyz[fixed], target, axis, normal)
                                if 0 <= fixed < 50
                                else dict.fromkeys(own, np.nan)
                            )
                            band = (
                                "release_chunk"
                                if c["protocol"] == "release_chunk"
                                else ("near_release_last15" if 0 <= fixed <= 14 else "earlier_descent")
                            )
                            row = {
                                "precision": precision,
                                "model": model,
                                "source": c["source"],
                                "protocol": c["protocol"],
                                "anchor_band": band,
                                "threshold": threshold,
                                "color": c["color"],
                                "episode": c["episode"],
                                "context": f"{group}:{i}",
                                "noise_draw": c["noise_draw"],
                                "anchor": frame,
                                "gt_release": release,
                                "gt_release_offset": fixed,
                                "opening_status": status,
                                "opening_observed": int(event is not None),
                                "already_open": int(status == "already_open"),
                                "opening_offset": event,
                                "opening_delay_frames": event - fixed if event is not None else np.nan,
                                "latest_confirmable_delay_frames": 47 - fixed,
                                "slot_separation_mm": separation * 1000,
                                "legacy_planar_mm": legacy_rmse,
                                "legacy_positive_slot_mm": legacy_positive,
                            }
                            row.update({"own_" + k: v for k, v in own.items()})
                            row.update({"fixed_" + k: v for k, v in fixed_metrics.items()})
                            row.update(
                                {
                                    "last_" + k: v
                                    for k, v in position_metrics(xyz[-1], target, axis, normal).items()
                                }
                            )
                            rows.append(row)
                        if c["protocol"] == "release_chunk":
                            status, gt_event = opening_event(gt_command[:, 5], 35)
                            gt_checks.append(
                                {
                                    "source": c["source"],
                                    "episode": c["episode"],
                                    "color": c["color"],
                                    "context": f"{group}:{i}",
                                    "status": status,
                                    "event": gt_event,
                                    "expected": fixed,
                                }
                            )
                        if (
                            precision == "native"
                            and c["noise_draw"] == 0
                            and (c["protocol"] == "release_chunk" or 0 <= fixed <= 14)
                        ):
                            _, event = opening_event(pred[:, 5], 35)
                            band = (
                                "release_chunk" if c["protocol"] == "release_chunk" else "near_release_last15"
                            )
                            traces.append(
                                {
                                    "model": model,
                                    "source": c["source"],
                                    "color": c["color"],
                                    "episode": c["episode"],
                                    "anchor": frame,
                                    "band": band,
                                    "xyz": xyz,
                                    "grip": pred[:, 5],
                                    "target": target,
                                    "gt_xyz": gt_xyz,
                                    "gt_grip": gt_command[:, 5],
                                    "gt_event": fixed,
                                    "event": event,
                                    "axis": axis,
                                    "cross": cross,
                                    "normal": normal,
                                    "separation": separation,
                                }
                            )
                        if precision == "native":
                            for j, pos in enumerate(xyz):
                                raw_traces.append(
                                    dict(
                                        model=model,
                                        source=c["source"],
                                        color=c["color"],
                                        episode=c["episode"],
                                        context=f"{group}:{i}",
                                        protocol=c["protocol"],
                                        noise_draw=c["noise_draw"],
                                        anchor=frame,
                                        chunk_index=j,
                                        x_m=pos[0],
                                        y_m=pos[1],
                                        z_m=pos[2],
                                        gripper=pred[j, 5],
                                        **position_metrics(pos, target, axis, normal),
                                    )
                                )
    summarize(rows, out)
    pd.DataFrame(raw_traces).to_csv(out / "native_forecast_points.csv.gz", index=False, compression="gzip")
    pd.DataFrame(gt_checks).drop_duplicates().to_csv(out / "demonstration_event_checks.csv", index=False)
    plot_all(traces, out)
    if any(sha(Path(p)) != h for p, h in hashes.items()):
        raise RuntimeError("Analysis input changed")
    write(
        out / "manifest.json",
        {
            "models": {m: manifest["models"][m] for m in MODELS},
            "model_sha256": {m: manifest["model_sha256"][m] for m in MODELS},
            "input_sha256": hashes,
            "task": "Task2",
            "thresholds": [25, 35, 45],
            "primary_threshold": 35,
            "persistence": 3,
            "fps": 30,
            "contexts_scored": len(rows) // 3,
            "source_roots": {k: str(v) for k, v in roots.items()},
            "plots": "All native release anchors, noise0, every episode/color/source; other noise and precision retained in CSV",
            "limits": [
                "Saved observations, not generated feedback or executed chunks",
                "Opening35x3 is a command proxy, not physical block release",
                "Same nominal gripper-frame URDF and unverified hardware calibration",
                "Own-event metrics censored if no confirmed event within50; always report coverage and common-event pairing",
                "Clean20 block segments come from4recording episodes",
                "Later corrected data remain separate, no pooling or tuned primary metric",
            ],
            "input_hashes_unchanged": True,
            "training": False,
            "hardware": False,
        },
    )
    (out / "COMPLETE").write_text("Read-only cached forecast/event audit complete.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir.resolve())


if __name__ == "__main__":
    main()
