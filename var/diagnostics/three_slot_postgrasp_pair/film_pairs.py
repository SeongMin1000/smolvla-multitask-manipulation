"""Record CoRL successful counterparts to all vanilla placement failures with no existing CoRL clip."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

expdir = Path("var/custom_goal_pair/three_slot_25layouts_75ep_20261123/goal_xy_experiment")
spec = importlib.util.spec_from_file_location("review_failures", expdir / "review_failures.py")
film = importlib.util.module_from_spec(spec)
spec.loader.exec_module(film)
out = film.OUT.parent / "postgrasp" / "media"
out.mkdir(exist_ok=True)
metadata = out.parent / "counterparts.json"
base = film.read_rows(film.BASE)
aux = film.read_rows(film.RUN / "final_test/episodes.csv")
records = json.loads(metadata.read_text()) if metadata.exists() else {}
def key(i, task):
    return f"{i:02}-{task}"
def requested(i, task):
    return (base[i, task]["placed"] == "False" and aux[i, task]["success"] == "True"
            and key(i, task) not in records)
def save(result, env):
    i, task = result["layout_id"], result["task"]
    row = aux[i, task]
    assert result["initial_sha256"] == row["initial_sha256"] == base[i,task]["initial_sha256"]
    assert result["seed"] == int(row["seed"])
    tag = key(i,task)
    dist = float(np.linalg.norm(np.asarray(result["final_xyz"]) - json.loads(row["final_xyz"])) * 1000)
    env.encode(out / (tag + ".mp4"))
    records[tag] = {"failure": result["failure"], "delta_mm":dist}
    film.atomic_write(metadata, json.dumps(records))
    print("recorded", tag, "drift mm", dist, flush=True)
if any(requested(i,task) for i,task in aux):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.15)
    with TemporaryDirectory(dir=Path(__file__).parent) as temporary:
        args = SimpleNamespace(device="cuda", output=Path(temporary), layouts=25, offset=5,
                               image_size=512, horizon=500, replan=10)
        film.experiment.evaluate_checkpoint(args, "matched", film.RUN / "checkpoints/030000",
            select_episode=requested, make_env=film.Recorded, on_episode=save)
