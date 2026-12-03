"""Reaggregate raw gradient geometry; check conservation and plot full-FT groups."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def canonical(name):
    match = re.search(r"text_model\.(?:model\.)?layers\.(\d+)\.(.*)", name)
    if match:
        rest = match[2]
        kind = "attention" if "attn" in rest else "mlp" if "mlp" in rest else "norm"
        return f"vlm.{int(match[1]):02d}.{kind}"
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    out = args.directory
    status = json.loads((out / "status.json").read_text())
    if not args.partial:
        assert status.get("complete") and status.get("unchanged_checkpoint")
    raw = pd.read_csv(out / "raw_geometry.csv")
    raw["a2"] = raw.norm_a ** 2
    raw["b2"] = raw.norm_b ** 2
    keys = ["condition", "color", "repeat", "stage", "window", "comparison"]
    total = raw[raw.group == "ALL"].set_index(keys)[["a2", "b2", "dot"]].sort_index()
    separate = raw[raw.group != "ALL"].groupby(keys)[["a2", "b2", "dot"]].sum().sort_index()
    np.testing.assert_allclose(total, separate, atol=1e-9, rtol=1e-8)
    raw["group"] = raw.group.map(canonical)
    df = raw.groupby(keys + ["group"], as_index=False)[["a2", "b2", "dot"]].sum()
    denom = np.sqrt(df.a2 * df.b2)
    df["cosine"] = np.where(denom > 1e-20, df["dot"] / denom, np.nan)
    df["conflict"] = df["dot"] < 0
    df["type"] = np.where(df.comparison.str.startswith("cross"), "cross", df.comparison)
    total_norms = df[df.group == "ALL"][keys + ["a2", "b2"]].rename(columns={"a2": "total_a2", "b2": "total_b2"})
    df = df.merge(total_norms, on=keys, validate="many_to_one")
    df["norm_fraction_a"] = np.sqrt(df.a2 / df.total_a2)
    df["norm_fraction_b"] = np.sqrt(df.b2 / df.total_b2)
    df.to_csv(out / "group_geometry.csv", index=False)
    summary = df.groupby(["window", "stage", "group", "type"]).agg(
        cosine=("cosine", "mean"), conflict_rate=("conflict", "mean"),
        mean_dot=("dot", "mean"), n=("cosine", "count"),
        mean_norm_fraction_a=("norm_fraction_a", "mean"),
        mean_norm_fraction_b=("norm_fraction_b", "mean")).reset_index()
    summary.to_csv(out / "group_summary.csv", index=False)
    pivot = summary.pivot(index=["window", "stage", "group"], columns="type", values="cosine")
    pivot["within_mean"] = (pivot.within_T1 + pivot.within_T2) / 2
    pivot["cross_minus_within"] = pivot.cross - pivot.within_mean
    pivot.reset_index().to_csv(out / "cross_vs_within.csv", index=False)
    # Macro-average within each color first; repeated draws aren't robot trials.
    per_color = df.groupby(["window", "stage", "group", "color", "type"]).cosine.mean().unstack("type")
    per_color["cross_minus_within"] = per_color.cross - (per_color.within_T1 + per_color.within_T2) / 2
    per_color.reset_index().to_csv(out / "by_color.csv", index=False)
    robustness = per_color.reset_index().groupby(["window", "stage", "group"]).agg(
        colors_cross_negative=("cross", lambda s: int((s < 0).sum())),
        colors_cross_below_within=("cross_minus_within", lambda s: int((s < 0).sum())),
        colors=("color", "nunique")).reset_index()
    ranking = pivot.reset_index().merge(robustness, on=["window", "stage", "group"])
    ranking.sort_values("cross_minus_within").to_csv(out / "ranked_groups.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blocks = sorted(g for g in df.group.unique() if re.fullmatch(r"(vision|vlm|expert)\.\d+\.(attention|mlp)", g))
    stages = ["approach", "post_grasp_transport", "pre_release"]
    fig, axes = plt.subplots(1, 4, figsize=(17, max(10, len(blocks) * .18)), constrained_layout=True)
    for ax, (window, metric) in zip(axes, [(15, "cross"), (15, "cross_minus_within"), (50, "cross"), (50, "cross_minus_within")], strict=True):
        matrix = pivot.reset_index().query("window == @window").pivot(index="group", columns="stage", values=metric).reindex(index=blocks, columns=stages)
        plotted = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu", aspect="auto")
        ax.set_yticks(range(len(blocks)), blocks, fontsize=6)
        ax.set_xticks(range(3), ["Approach", "Transport", "Pre-release"], rotation=30, ha="right")
        ax.set_title(f"First {window} actions\n{metric}")
    fig.colorbar(plotted, ax=axes, shrink=.3, label="Cosine / difference; red = negative")
    fig.suptitle("575 checkpoint 285k: local FM gradient geometry (not causal or robot-success evidence)")
    fig.savefig(out / "layer_conflict.png", dpi=160)
    fig.savefig(out / "layer_conflict.pdf")
    plt.close(fig)
    parameters = json.loads((out / "parameters.json").read_text())
    connectivity = pd.read_csv(out / "connectivity.csv")
    manifest = json.loads((out / "manifest.json").read_text())
    episodes = {task: sorted({c["episode"] for p in manifest["plan"] for label in [task+"A", task+"B"] for c in p[label]}) for task in ["Task1", "Task2"]}
    validation = dict(complete=status.get("complete", False), aggregate_conservation_passed=True,
        comparisons=len(total), groups=df.group.nunique(),
        trainable_parameters=sum(p["count"] for p in parameters if p["trainable"]),
        total_parameters=sum(p["count"] for p in parameters),
        disconnected_parameters=connectivity.loc[~connectivity.has_gradient, "name"].unique().tolist(),
        unique_episodes={k: len(v) for k,v in episodes.items()}, episodes=episodes,
        finite_cosines=int(df.cosine.notna().sum()), undefined_cosines=int(df.cosine.isna().sum()))
    (out / "validation.json").write_text(json.dumps(validation, indent=2))
    print(summary[summary.group == "ALL"].to_string(index=False))
    print("\nMost negative cross-minus-within, local placement:")
    print(ranking.query("window == 15 and stage == 'pre_release'").sort_values("cross_minus_within").head(12).to_string(index=False))


if __name__ == "__main__":
    main()
