"""Run the vanilla 30k checkpoint from the verified states used for the MoE intervention."""
import csv
from contextlib import ExitStack

import numpy as np
import torch

from closed_loop import HERE, RUNS, PROMPTS, REPLAN, TASKS, ThreeSlots, Trial, infer, layouts, load, observations


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    model = load(RUNS / "three_slot_off_30000/checkpoints/030000")
    policy = model[0]
    assert policy.config.n_obs_steps == 1
    with (HERE / "closed_loop_release.csv").open() as source:
        controls = {(int(r["layout_id"]), r["task"]): r for r in csv.DictReader(source) if r["mode"] == "normal"}
    path = HERE / "vanilla_hover_release.csv"
    with path.open("a+") as stream:
        stream.seek(0)
        completed = {(int(r["layout_id"]),r["task"]) for r in csv.DictReader(stream)}
        for lid, layout in layouts("eval", 25, 5):
            if all((lid, task) in completed for task in TASKS):
                continue
            assert not any((lid, task) in completed for task in TASKS)
            policy.reset()
            rng = torch.Generator(device="cuda").manual_seed(271828 + lid)
            with ExitStack() as cleanup:
                trials = []
                for task in TASKS:
                    env = ThreeSlots(layout)
                    cleanup.callback(env.close)
                    t = Trial(env, task)
                    control = controls[lid, task]
                    assert t.fingerprints == control["start_sha256"]
                    assert t.prefix == int(control["prefix_steps"])
                    trials.append(t)
                while not all(t.done for t in trials):
                    noise = torch.randn((1, policy.config.chunk_size, policy.config.max_action_dim),
                                        generator=rng, device="cuda").repeat(len(TASKS),1,1)
                    batch = dict(observations(trials), task=[PROMPTS[task] for task in TASKS])
                    chunks, _ = infer(model, batch, noise, return_batch=True)
                    assert chunks.shape == (2,50,7) and np.isfinite(chunks).all()
                    for trial, chunk in zip(trials, chunks, strict=True):
                        for action in chunk[:REPLAN]:
                            trial.advance(action)
                results = [trial.result(lid, "vanilla") for trial in trials]
            writer = csv.DictWriter(stream, fieldnames=results[0])
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerows(results)
            stream.flush()
            print("finished",lid,[r["placed"] for r in results],flush=True)


if __name__ == "__main__":
    main()
