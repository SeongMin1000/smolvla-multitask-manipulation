"""Task2 evaluator controls from real demonstrations and bounded nominal-FK joint perturbations.

No policy inference, training, hardware or modification of existing score definitions.
Task1 controls have different observations and are phase-aligned at command opening;
they are not counterfactual labels for the same camera input.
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
from lerobot.grad_project.tools.lora_sp_long_evaluate import error_metrics
from lerobot.grad_project.training.lora_sp_preflight import sha, write

COLORS = ["Red", "Yellow", "Wood", "Green", "Blue"]
FAMILIES = ["clean", "original865", "later"]


def ranking_auc(correct, incorrect):
    """P(incorrect score > correct score), half credit for ties; high error means wrong."""
    a, b = np.asarray(correct), np.asarray(incorrect)
    if not len(a) or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Need finite nonempty control groups")
    delta = b[:, None] - a[None, :]
    return float(((delta > 0) + 0.5 * (delta == 0)).mean())


def score_positions(predicted, target, axis, normal):
    error = np.asarray(predicted) - target
    error -= (error @ normal)[..., None] * normal
    measured = error_metrics(error * 1000, axis, np.zeros(len(error)))
    return {
        "planar_rmse_mm": float(np.sqrt(measured["squared"] / len(error))),
        "positive_slot_mm": measured["positive"] / len(error),
        "endpoint_planar_mm": float(np.linalg.norm(error[-1]) * 1000),
        "peak_planar_mm": measured["peak_planar_mm"],
    }


def solve_joint_offsets(fk, initial, targets, max_delta=25.0, iterations=60, tolerance=0.00005):
    """Damped numerical-Jacobian IK in the nominal URDF, all five arm axes, gripper unchanged.

    This constructs scoring controls, not verified reachable/safe robot trajectories.
    Return every residual; failed requests must remain in the report.
    """
    original = np.asarray(initial, dtype=float)
    q = original.copy()
    target = np.asarray(targets, dtype=float)
    if q.ndim != 2 or q.shape[1] != 6 or target.shape != (len(q), 3):
        raise ValueError("Expected N-by6 commands and N-by3 targets")
    if not np.isfinite(q).all() or not np.isfinite(target).all():
        raise ValueError("Nonfinite control")
    for _ in range(iterations):
        error = target - fk.points(q)
        active = np.linalg.norm(error, axis=1) > tolerance
        if not active.any():
            break
        current = q[active]
        jacobian = np.empty((len(current), 3, 5))
        for j in range(5):
            plus, minus = current.copy(), current.copy()
            plus[:, j] += 0.001
            minus[:, j] -= 0.001
            jacobian[:, :, j] = (fk.points(plus) - fk.points(minus)) / 0.002
        jt = jacobian.transpose(0, 2, 1)
        dual = np.linalg.solve(jacobian @ jt + np.eye(3) * 1e-8, error[active, :, None])
        step = (jt @ dual)[..., 0].clip(-2, 2)
        q[active, :5] = np.clip(
            current[:, :5] + step, original[active, :5] - max_delta, original[active, :5] + max_delta
        )
    residual = np.linalg.norm(fk.points(q) - target, axis=1)
    return q, residual


def make_segments(root, manifest, roots, fk):
    actions = source_parts(roots, manifest["groups"])
    selected = {}
    for contexts in manifest["groups"].values():
        for c in contexts:
            if c["protocol"] != "release_chunk" or c["noise_draw"] != 0:
                continue
            episode = c["episode"] + (625 if c["source"] == "Task1_branch" else 0)
            key = (c["source"], c["task"], c["color"], episode)
            if key in selected:
                raise RuntimeError("Duplicate control segment")
            release = c["release_frame"]
            if release < 15:
                raise RuntimeError("Insufficient pre-opening frames")
            q = actions[c["dataset"], episode][release - 15 : release].copy()
            selected[key] = {
                "source": c["source"],
                "task": c["task"],
                "color": c["color"],
                "episode": episode,
                "release": release,
                "q": q,
                "xyz": fk.points(q),
                "id": f"{c['source']}:{episode}:{c['color']}",
            }
    return list(selected.values())


def family_segments(segments, family, color):
    source = {"clean": "clean", "original865": "Original865_Task2", "later": "Task2_later_branch"}[family]
    t1source = "clean" if family == "clean" else "Task1_branch"
    t1 = [s for s in segments if s["source"] == t1source and s["task"] == "Task1" and s["color"] == color]
    t2 = [s for s in segments if s["source"] == source and s["task"] == "Task2" and s["color"] == color]
    if len(t1) < 2 or len(t2) < 2:
        raise RuntimeError("Need at least two independent recordings per task/color")
    return t1, t2


def natural_controls(segments, slots, normal, out):
    rows, ranking, classification = [], [], []
    for family in FAMILIES:
        for color in COLORS:
            t1, t2 = family_segments(segments, family, color)
            slot = slots["clean" if family == "clean" else "branch", color]
            for ref in t2:
                axis = slot - ref["xyz"][-1]
                axis -= (axis @ normal) * normal
                separation = np.linalg.norm(axis)
                if separation <= 0.005:
                    raise RuntimeError("Unidentifiable slot direction")
                axis /= separation
                for label, candidates in [
                    ("self_Task2", [ref]),
                    ("other_Task2", [s for s in t2 if s["id"] != ref["id"]]),
                    ("wrong_Task1", t1),
                ]:
                    for s in candidates:
                        rows.append(
                            dict(
                                family=family,
                                color=color,
                                reference=ref["id"],
                                candidate=s["id"],
                                label=label,
                                slot_separation_mm=separation * 1000,
                                **score_positions(s["xyz"], ref["xyz"], axis, normal),
                            )
                        )
                current = [
                    r
                    for r in rows
                    if r["family"] == family and r["color"] == color and r["reference"] == ref["id"]
                ]
                for metric in ["planar_rmse_mm", "positive_slot_mm", "endpoint_planar_mm"]:
                    correct = [r[metric] for r in current if r["label"] == "other_Task2"]
                    incorrect = [r[metric] for r in current if r["label"] == "wrong_Task1"]
                    ranking.append(
                        {
                            "family": family,
                            "color": color,
                            "reference": ref["id"],
                            "metric": metric,
                            "auc": ranking_auc(correct, incorrect),
                            "correct_candidates": len(correct),
                            "incorrect_candidates": len(incorrect),
                        }
                    )
            # Separate endpoint geometry sanity check. Each tested point is excluded from its prototype.
            for s in t1 + t2:
                prototypes = []
                for group in [t1, t2]:
                    points = [other["xyz"][-1] for other in group if other["id"] != s["id"]]
                    prototypes.append(np.median(points, axis=0))
                ds = []
                for point in prototypes:
                    delta = s["xyz"][-1] - point
                    delta -= (delta @ normal) * normal
                    ds.append(float(np.linalg.norm(delta) * 1000))
                predicted = "Task1" if ds[0] < ds[1] else "Task2"
                classification.append(
                    {
                        "family": family,
                        "color": color,
                        "candidate": s["id"],
                        "task": s["task"],
                        "predicted": predicted,
                        "correct": int(predicted == s["task"]),
                        "distance_Task1_mm": ds[0],
                        "distance_Task2_mm": ds[1],
                        "classification_margin_mm": abs(ds[0] - ds[1]),
                    }
                )
    pd.DataFrame(rows).to_csv(out / "natural_control_scores.csv", index=False)
    rank = pd.DataFrame(ranking)
    rank.to_csv(out / "ranking_by_reference.csv", index=False)
    rank.groupby(["family", "color", "metric"], as_index=False).auc.mean().to_csv(
        out / "ranking_by_color.csv", index=False
    )
    rank.groupby(["family", "color", "metric"], as_index=False).auc.mean().groupby(
        ["family", "metric"], as_index=False
    ).auc.mean().to_csv(out / "ranking_macro.csv", index=False)
    pd.DataFrame(classification).to_csv(out / "leave_one_out_goal_classification.csv", index=False)
    return rows


def shifted_controls(segments, slots, normal, fk, out):
    requests = []
    qs, targets = [], []
    for s in segments:
        if s["task"] != "Task2":
            continue
        family = {"clean": "clean", "Original865_Task2": "original865", "Task2_later_branch": "later"}[
            s["source"]
        ]
        axis = slots["clean" if family == "clean" else "branch", s["color"]] - s["xyz"][-1]
        axis -= (axis @ normal) * normal
        axis /= np.linalg.norm(axis)
        for profile in ["uniform_last15", "ramp_last15"]:
            weight = np.ones(15) if profile == "uniform_last15" else np.linspace(0, 1, 15)
            for mm in [10, 20]:
                qs.append(s["q"])
                targets.append(s["xyz"] + weight[:, None] * axis * (mm / 1000))
                requests.append(
                    {
                        "segment": s,
                        "family": family,
                        "profile": profile,
                        "requested_mm": mm,
                        "weight": weight,
                        "axis": axis,
                    }
                )
    initial = np.stack(qs)
    targets = np.stack(targets)
    solution, residual = solve_joint_offsets(fk, initial.reshape(-1, 6), targets.reshape(-1, 3))
    solution = solution.reshape(initial.shape)
    residual = residual.reshape(len(requests), 15) * 1000
    np.savez_compressed(
        out / "injected_joint_commands.npz",
        initial=initial,
        requested_xyz_m=targets,
        solution=solution,
        residual_mm=residual,
    )
    rows = []
    for i, r in enumerate(requests):
        s = r["segment"]
        position = fk.points(solution[i])
        row = dict(
            family=r["family"],
            color=s["color"],
            episode=s["episode"],
            profile=r["profile"],
            requested_mm=r["requested_mm"],
            max_target_residual_mm=float(residual[i].max()),
            within_0p05mm=int(residual[i].max() <= 0.05),
            joint_delta_max_degrees=float(np.abs(solution[i, :, :5] - initial[i, :, :5]).max()),
            gripper_unchanged=bool(np.array_equal(solution[i, :, 5], initial[i, :, 5])),
            expected_mean_slot_mm=float(r["weight"].mean() * r["requested_mm"]),
            **score_positions(position, s["xyz"], r["axis"], normal),
        )
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "injection_scores.csv", index=False)
    frame.groupby(["family", "profile", "requested_mm"], as_index=False)[
        [
            "planar_rmse_mm",
            "positive_slot_mm",
            "endpoint_planar_mm",
            "max_target_residual_mm",
            "within_0p05mm",
        ]
    ].mean().to_csv(out / "injection_summary.csv", index=False)
    return frame


def plots(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = pd.read_csv(out / "ranking_by_color.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for ax, family in zip(axes, FAMILIES, strict=True):
        for i, metric in enumerate(["planar_rmse_mm", "positive_slot_mm", "endpoint_planar_mm"]):
            values = frame[(frame.family == family) & (frame.metric == metric)].set_index("color").loc[COLORS]
            ax.bar(np.arange(5) + (i - 1) * 0.24, values.auc, width=0.24, label=metric)
        ax.axhline(0.5, color="gray", ls=":")
        ax.set_xticks(np.arange(5), COLORS, rotation=20)
        ax.set_ylim(0, 1.07)
        ax.set_title(family)
        ax.set_ylabel("P(Task1 error > different Task2 error)")
        ax.legend(fontsize=6)
    fig.suptitle("Real demonstration controls, aligned last15 pre-opening commands; no shared observations")
    fig.tight_layout()
    fig.savefig(out / "real_control_discrimination.png", dpi=160)
    fig.savefig(out / "real_control_discrimination.pdf")
    plt.close(fig)
    frame = pd.read_csv(out / "injection_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, profile in zip(axes, ["uniform_last15", "ramp_last15"], strict=True):
        for family in FAMILIES:
            a = frame[(frame.family == family) & (frame.profile == profile)].sort_values("requested_mm")
            ax.plot(a.requested_mm, a.positive_slot_mm, "o-", label=family)
        ax.plot([0, 20], [0, 20 if profile == "uniform_last15" else 10], "k--", label="expected mean")
        ax.set(
            xlabel="Requested final displacement toward slot (mm)",
            ylabel="Measured mean positive slot error (mm)",
            title=profile,
        )
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "joint_injection_check.png", dpi=160)
    fig.savefig(out / "joint_injection_check.pdf")
    plt.close(fig)


def run(out):
    root = lerobot_root()
    sys.path.insert(0, str(root / "project/scripts/tools"))
    from analyze_smolvla_descent_slot_direction import URDFFK

    context_path = root / "var/research/task_prompt_conditioning_20261019/manifest.json"
    dataset_path = root / "outputs/train/smolvla_position_late_pilot_20261029/evaluation/manifest.json"
    geometry = root / "outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation"
    geo_path = geometry / "validation.json"
    slots_path = geometry / "task1_slot_references.csv"
    manifest = json.loads(context_path.read_text())
    geo = json.loads(geo_path.read_text())
    roots = {k: Path(v) for k, v in json.loads(dataset_path.read_text())["roots"].items()}
    fk = URDFFK(geo["urdf"])
    fk.validate()
    normal = np.asarray(geo["table_plane_normal"])
    slots = {
        (r.source, r.color): np.array([r.x_m, r.y_m, r.z_m])
        for r in pd.read_csv(slots_path).itertuples()
        if r.tcp_local_z_offset_m == 0
    }
    files = [
        context_path,
        dataset_path,
        geo_path,
        slots_path,
        Path(geo["urdf"]),
        Path(__file__),
        root / "project/scripts/tools/analyze_smolvla_descent_slot_direction.py",
        root / "src/lerobot/grad_project/tools/lora_sp_long_evaluate.py",
    ]
    files += [p for base in roots.values() for p in base.glob("data/**/*.parquet")]
    pins = {str(p): sha(p) for p in files}
    out.mkdir(parents=True, exist_ok=False)
    segments = make_segments(root, manifest, roots, fk)
    pd.DataFrame([{k: v for k, v in s.items() if k not in ["q", "xyz"]} for s in segments]).to_csv(
        out / "segments.csv", index=False
    )
    natural = natural_controls(segments, slots, normal, out)
    injections = shifted_controls(segments, slots, normal, fk, out)
    plots(out)
    assert all(sha(Path(p)) == h for p, h in pins.items())
    write(
        out / "manifest.json",
        {
            "input_sha256": pins,
            "segments": len(segments),
            "natural_comparisons": len(natural),
            "joint_control_sequences": len(injections),
            "window": "15raw30Hzcommands before recorded opening; event alignment, no phase interpolation",
            "positive_controls": "other same-color Task2 demonstration, excluding self from ranking",
            "negative_controls": "actual same-color Task1 last15commands; different recordings and observations",
            "self_control": "sanity only, never in AUC",
            "primary_metrics": "Existing planar RMSE and positive-slot projection, plus endpoint planar distance",
            "secondary": "Leave-one-out nearest endpoint prototype classification; not a trained policy",
            "injection": "25degree perturbation cap,60DLSiterations,0.05mm nominalFK tolerance; no hardware safety/reachability claim",
            "hashes_unchanged": True,
            "training": False,
            "hardware": False,
            "limits": [
                "CandidateURDF/calibration not physically validated",
                "Different recordings and camera inputs, not a causal prompt swap",
                "Phase-aligned real trajectories, not an executable stitched rollout",
                "Small fixed sample and reused slot directions; pairs not independent trials",
                "AUC and LOO classification only distinguish constructed geometric controls, not physical success or policy efficacy",
                "Later corrected data separate, sharedTask1negative pool reused with original/later",
            ],
        },
    )
    (out / "COMPLETE").write_text(
        "Read-only real-trajectory and joint-injected evaluator controls complete.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir.resolve())


if __name__ == "__main__":
    main()
