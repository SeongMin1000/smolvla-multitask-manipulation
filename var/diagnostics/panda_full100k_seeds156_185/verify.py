"""Check paired scenes, recorded frames, trajectory lengths and evaluation totals."""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

base = Path("/mnt/sda1/lerobot_experiments/panda_rgb150_full_ft_100k_20261201")
full_evaluation = base / "heldout_156_185"
expert_only = "--expert-only" in sys.argv[1:]
if expert_only:
    base = base.parent / "panda_rgb150_expert_only_100k_20261130"
site = base / "heldout_156_185/site"
head_to_head = {}
rows = json.loads((site / "catalog.json").read_text())
keys = {(r["seed"], r["task"]) for r in rows}
assert len(rows) == 60 and keys == {(s, t) for s in range(156,186) for t in ("slot","stack")}
wins = Counter()
paired = {}
orders = Counter()
poses = set()
for row in rows:
    seed, task = row["seed"], row["task"]
    tag = f"{seed}-{task}"
    episode = json.loads((site.parent / "episodes" / (tag+".json")).read_text())
    assert episode["checkpoint"] == 100000 and all(row[key] == episode[key] for key in row)
    assert (site/"traces"/(tag+".bin")).stat().st_size == 60*row["steps"]
    assert (site/"media"/(tag+".jpg")).stat().st_size > 0
    info = json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
            "stream=width,height,nb_frames,r_frame_rate,duration,codec_name","-of","json",str(site/"media"/(tag+".mp4"))]))["streams"][0]
    assert (info["width"],info["height"],info["r_frame_rate"],info["codec_name"]) == (1024,512,"20/1","h264")
    assert int(info["nb_frames"]) == row["steps"] and abs(float(info["duration"])-row["steps"]/20)<1e-6
    wins[task] += row["success"]
    paired.setdefault(seed,{})[task] = row["success"]
    spawn = episode["spawn"]
    if expert_only:
        full = json.loads((full_evaluation / "episodes" / (tag + ".json")).read_text())
        assert (seed, task, spawn, episode["checkpoint"]) == (full["seed"], full["task"], full["spawn"], full["checkpoint"])
        head_to_head.setdefault(task, Counter())[(episode["success"], full["success"])] += 1
    poses.add(json.dumps(spawn,sort_keys=True))
    if task == "slot":
        order = tuple(sorted(spawn, key=lambda c:spawn[c]["xy"][1]))
        orders[order] += 1
    else:
        slot = json.loads((site.parent/"episodes"/f"{seed}-slot.json").read_text())
        assert slot["spawn"] == spawn
assert len(poses) == 30 and sorted(orders.values()) == [5]*6
assert not list((site/"media").glob("*.partial*"))
print("wins", dict(wins))
if expert_only:
    print("paired model outcomes (expert, full)", head_to_head)
print("paired", {key:sum((r['slot'],r['stack'])==key for r in paired.values()) for key in [(True,True),(True,False),(False,True),(False,False)]})
print("first examples per outcome", {key:next((s for s,r in paired.items() if (r['slot'],r['stack'])==key),None) for key in [(True,True),(True,False),(False,True),(False,False)]})
