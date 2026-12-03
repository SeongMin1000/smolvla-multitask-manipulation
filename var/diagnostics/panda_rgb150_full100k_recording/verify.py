"""Verify one encoded camera pair per original held-out episode."""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

run = Path("/mnt/sda1/lerobot_experiments/panda_rgb150_full_ft_100k_20261201")
step = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
assert step in (30000, 60000, 100000)
checkpoint = f"{step:06d}"
work = Path(__file__).resolve().parent
site = run / "rollout_video_site" if step == 100000 else work.parents[2] / "var/sites/panda-rgb-rollout-10k/dist" / f"fullft-{step//1000}k"
logs = run / "rollout_recording" if step == 100000 else work / checkpoint
catalog = json.loads((site / "catalog.json").read_text())
assert len(catalog) == 60
assert {(r["seed"], r["task"]) for r in catalog} == {(s, t) for s in range(126, 156) for t in ("slot", "stack")}
original_wins, replay_wins = Counter(), Counter()
outcome_changes, trajectory_changes = [], []
for row in catalog:
    task = row["task"]
    key = f"{row['seed']}-{task}"
    with np.load(run / "heldout" / checkpoint / (key + ".npz")) as f:
        orig = json.loads(str(f["meta"]))
    replay = json.loads((logs / (key + ".json")).read_text())
    assert all(row[k] == replay[k] for k in row)
    assert (site / "traces" / (key + ".bin")).stat().st_size == orig["steps"] * 15 * 4
    assert (site / "media" / (key + ".jpg")).stat().st_size > 0
    video = site / "media" / (key + ".mp4")
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
               "stream=nb_frames,r_frame_rate,width,height,codec_name,duration", "-of", "json", str(video)]
    info, = json.loads(subprocess.check_output(command))["streams"]
    assert int(info["nb_frames"]) == row["steps"] and float(info["duration"]) == row["steps"]/20, key
    assert (info["width"], info["height"], info["r_frame_rate"], info["codec_name"]) == (1024, 512, "20/1", "h264")
    original_wins[task] += int(orig["success"])
    replay_wins[task] += int(row["success"])
    if row["success"] != orig["success"]:
        outcome_changes.append(key)
    if replay["max_common_xyz_error_mm"] != 0 or row["steps"] != orig["steps"]:
        trajectory_changes.append(key)
assert not list((site/"media").glob("*.partial.mp4"))
print(json.dumps(dict(videos=len(catalog), original=original_wins, replay=replay_wins,
                      different_outcomes=outcome_changes, different_xyz=trajectory_changes),indent=2))
