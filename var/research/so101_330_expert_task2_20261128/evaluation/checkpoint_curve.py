"""Summarize the same saved release scenes across the expert-only A/B checkpoints."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
base = out.parents[1] / "so101_330_task2_loss_ablation_20261127" / "evaluation" / "BASE_000000"
keys = ["source", "ep", "color"]
refs = pd.read_csv(base.with_suffix(".csv")).set_index(keys).sort_index()
assert refs.index.is_unique

rows = []
for step in [0, 2500, 5000, 10000]:
    row = {"step": step}
    for arm, prefix in [("OFF", "A"), ("ON", "B")]:
        path = out / f"{arm}_{step:06d}" if step else base
        metrics = json.loads(path.with_suffix(".json").read_text())
        predictions = pd.read_csv(path.with_suffix(".csv")).set_index(keys).sort_index()
        assert refs.index.equals(predictions.index) and np.allclose(predictions.demo_mm, refs.demo_mm)
        for source in ["later", "original"]:
            values = predictions.loc[source].error_mm.groupby("color").mean()
            mean = metrics[source]["equal_color_mean_error_mm"]
            assert np.isclose(mean, values.mean())
            row[f"{prefix}_{source}_centerward_mm"] = mean
        row[f"{prefix}_stack_train_domain_3d_mm"] = metrics["stack_training_domain"]["mean_fk_error_3d_mm"]
        row[f"{prefix}_stack_train_domain_fm"] = metrics["stack_training_domain"]["mean_fm_loss"]
        row[f"{prefix}_later_opposite_10"] = metrics["later"]["opposite_10"]
    row["later_B_minus_A_mm"] = row["B_later_centerward_mm"] - row["A_later_centerward_mm"]
    rows.append(row)

curve = pd.DataFrame(rows)
curve.to_csv(out / "checkpoint_curve.csv", index=False)
print(curve.round(3).to_string(index=False))
