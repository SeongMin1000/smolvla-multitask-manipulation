"""Plot the paired B-minus-A gaps for both 10k training methods."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

out = Path(__file__).resolve().parent
old = out.parents[1] / "so101_330_task2_loss_ablation_20261127" / "release_sweep"
methods = [("Full fine-tuning", old, "#596a91"), ("Expert-only", out, "#178077")]
records = []
for method, path, _ in methods:
    df = pd.read_csv(path / "summary.csv")
    selected = df[df.seconds.isin([-3, -2, -1])].copy()
    assert len(selected) == 6
    selected["method"] = method
    records.append(selected)
result = pd.concat(records, ignore_index=True)
result.to_csv(out / "matched_methods.csv", index=False)
fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.4, 3.8), layout="constrained")
for ax, (source, title) in zip(axes, [("HIL", "Additional collection · 117 placements"),
                                     ("original", "Original collection · 150 placements")]):
    ax.axhline(0, linewidth=0.9, color="0.45")
    for method, _, color in methods:
        subset = result[(result.method == method) & (result.source == source)].sort_values("seconds")
        ax.plot(subset.seconds, subset.gap, marker="o", color=color, label=method)
    ax.set_title(title, fontsize=11)
    ax.set_xticks([-3, -2, -1], ["3", "2", "1"])
    ax.set_xlabel("Seconds before demonstrated release")
    ax.grid(axis="y", linewidth=0.5, alpha=0.35)
axes[0].set_ylabel("B minus A toward center (mm)")
axes[0].legend(frameon=False)
fig.suptitle("Task 1 · predicted movement over the next 0.5 s")
fig.savefig(out / "matched_methods.png", dpi=180)
print(result[["source","seconds","method","A","B","gap"]].round(2).to_string(index=False))
