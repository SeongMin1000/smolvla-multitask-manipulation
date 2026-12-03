"""Reconstruct the placements sampled through the last complete row in the live log."""
import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
RUN = Path("/mnt/sda1/lerobot_experiments/panda_rgb150_expert_only_100k_20261130")
config = json.loads((RUN / "run.json").read_text())
episodes = json.loads((Path(config["dataset"]) / "meta/scenarios.json").read_text())
with (RUN / "step_metrics.csv").open() as f:
    rows = list(csv.DictReader(f))
assert [int(row["step"]) for row in rows] == list(range(1, len(rows)+1))
assert all(row["frames"] == 1128 and row["seed"] == i//2 for i,row in enumerate(episodes))
frames = np.empty((len(rows),12), dtype=int)
for step in range(1,len(rows)+1):
    rng = np.random.default_rng([config["seed"],step])
    rng.integers(75,size=12)
    frames[step-1] = rng.integers(1128,size=12)
colors = {}
for i in range(3):
    bounds = {(p["color"],p["phases"]["place"],p["phases"]["release_rise"])
              for row in episodes for p in [row["placements"][i]]}
    (color,start,end), = bounds
    inside = (start<=frames)&(frames<end)
    full = inside & (frames+49<end)
    colors[color] = dict(observed_pairs=int(inside.sum()), full_pairs=int(full.sum()),
                         full_updates=int(full.any(axis=1).sum()), max_full_pairs=int(full.sum(axis=1).max()))
conflicts = int(rows[-1]["cumulative_conflicts"])
result = dict(through_step=len(rows), training_conflicts=conflicts, last_1000=sum(int(r["conflict"]) for r in rows[-1000:]), colors=colors)
(OUT / "exposures.json").write_text(json.dumps(result,indent=2))
print(result)
