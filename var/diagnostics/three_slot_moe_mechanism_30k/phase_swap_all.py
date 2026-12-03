"""Replay both native models and both crossovers for every designated three-slot evaluation layout."""
import argparse
import csv
import json
from time import monotonic

import torch
from swap_at_hover_time import CUT, HERE, RUN, layouts, load, rollout
from lerobot.grad_project.simulation.panda_three_slots import SLOTS


OUT = HERE / "phase_swap_all"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    assert 0 <= args.worker < args.workers
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    models = {k:load(run/"checkpoints/030000") for k,run in RUN.items()}
    assert all(m[0].config.n_obs_steps==1 for m in models.values())
    references = {}
    for model,run in RUN.items():
        for cohort in ("final_test","dev_030000"):
            with (run/cohort/"episodes.csv").open() as stream:
                for row in csv.DictReader(stream):
                    references[model,int(row["layout_id"]),row["task"]] = row
    schedule = list(layouts("eval",25,5)) + list(layouts("eval",5,0))
    for i,(lid,layout) in enumerate(schedule):
        if i % args.workers != args.worker:
            continue
        for task in SLOTS:
            for prefix in RUN:
                path = OUT / f"{lid:02d}_{task}_{prefix}.json"
                if path.exists():
                    continue
                began = monotonic()
                cache = {"actions":[]}
                native = rollout(lid,layout,models,prefix,prefix,task,prefix_cache=cache)
                ref = references[prefix,lid,task]
                assert len(cache["actions"]) == CUT and native["initial"] == ref["initial_sha256"]
                native["reference_xy_mm"] = float(ref["xy_error_mm"])
                native["reference_placed"] = ref["placed"]=="True"
                native["reference_success"] = ref["success"]=="True"
                opposite = next(k for k in models if k != prefix)
                crossed = rollout(lid,layout,models,prefix,opposite,task,prefix_cache=cache)
                assert native["initial"] == crossed["initial"] and native["at_cut"] == crossed["at_cut"], (
                    lid, task, prefix, native["at_cut"], crossed["at_cut"])
                for row in (native,crossed):
                    row["seed"] = 271828 + lid
                    row["cohort"] = "final" if lid>=5 else "dev"
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps([native,crossed],allow_nan=False)+"\n")
                temp.replace(path)
                print(lid,task,prefix,round(native["xy_error_mm"]-native["reference_xy_mm"],4),
                      round(monotonic()-began,1),flush=True)


if __name__ == "__main__":
    main()
