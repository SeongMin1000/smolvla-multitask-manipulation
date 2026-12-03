"""Replay the stored 5k diagnostic batches and per-task flow seeds at checkpoint 10k."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
GREEN = OUT.parent / "panda_rgb150_green_postgrasp_5k"
COLOR = OUT.parent / "panda_rgb150_color_descent_5k"
sys.path.insert(0, str(GREEN))
import probe

REGIONS = ("whole", "green_after_grasp", "red", "yellow", "green_place", "mixed")


def make_plan(ds):
    starts = np.array([ep["dataset_from_index"] for ep in ds.meta.episodes]).reshape(-1, 2)
    batches = {}
    for source in (GREEN, COLOR):
        with (source / "batches.csv").open() as f:
            for row in csv.DictReader(f):
                key = int(row["trial"]), row["region"]
                assert key not in batches
                batches[key] = row
    plan = []
    for trial in range(probe.TRIALS):
        for region in REGIONS:
            row = batches[trial, region]
            scenes, frames = (json.loads(row[field]) for field in ("scenes", "frames"))
            pair = (starts[scenes] + np.asarray(frames)[:, None]).T.tolist()
            plan.append((trial, region, scenes, frames, pair))
    assert len(plan) == len(batches)
    bounds = json.loads((GREEN / "summary.json").read_text())["green_lift_place_release"]
    return plan, bounds


if __name__ == "__main__":
    probe.OUT = OUT
    probe.CHECKPOINT = probe.RUN / "checkpoints" / "010000"
    probe.REGIONS = REGIONS
    probe.make_plan = make_plan
    probe.main()
