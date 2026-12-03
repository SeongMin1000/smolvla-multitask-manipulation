"""Match descent phase, scene, and flow draws to the existing green descent probe."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent / "panda_rgb150_green_postgrasp_5k"
sys.path.insert(0, str(PREVIOUS))
import probe as common

COLORS = ("red", "yellow", "green")
NEW_GROUPS = ("red", "yellow", "mixed")
with (PREVIOUS / "batches.csv").open() as fp:
    green = [row for row in csv.DictReader(fp) if row["region"] == "green_place"]
assert [int(row["trial"]) for row in green] == list(range(common.TRIALS))

def descent_plan(ds):
    scenarios = json.loads((common.ROOT / "meta/scenarios.json").read_text())
    starts = np.array([ep["dataset_from_index"] for ep in ds.meta.episodes]).reshape(-1, 2)
    frames_per_color = []
    for i, color in enumerate(COLORS):
        placements = [s["placements"][i] for s in scenarios]
        assert all(p["color"] == color for p in placements)
        bounds = {(p["phases"]["place"], p["phases"]["release_rise"]) for p in placements}
        assert len(bounds) == 1
        frames_per_color.append(bounds.pop())
    first, end = np.array(frames_per_color).T
    rng = np.random.default_rng(11550)
    plan = []
    for row in green:
        trial = int(row["trial"])
        scenes = np.array(json.loads(row["scenes"]))
        offset = np.array(json.loads(row["frames"])) - first[2]
        mixed = rng.permutation(np.repeat(np.arange(3), 4))
        for region in NEW_GROUPS:
            colors = mixed if region == "mixed" else np.full(12,COLORS.index(region))
            frames = first[colors] + offset
            assert np.all((offset >= 0) & (frames + 49 < end[colors]))
            indices = (starts[scenes] + frames[:,None]).T.tolist()
            plan.append((trial,region,scenes.tolist(),frames.tolist(),indices))
    return plan, frames_per_color

if __name__ == "__main__":
    common.OUT = OUT
    common.REGIONS = NEW_GROUPS
    common.make_plan = descent_plan
    common.main()
    path = OUT / "summary.json"
    result = json.loads(path.read_text())
    result["descent_bounds_frames"] = dict(zip(COLORS, result.pop("green_lift_place_release")))
    original = json.loads((PREVIOUS/"summary.json").read_text())
    assert original["checkpoint"] == result["checkpoint"]
    result["results"]["green"] = original["results"]["green_place"]
    result["reference_whole_episode"] = original["results"]["whole"]
    result["green_source"] = str(PREVIOUS/"batches.csv")
    path.write_text(json.dumps(result,indent=2))
