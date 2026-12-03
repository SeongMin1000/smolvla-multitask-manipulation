"""Paired slot rollouts from the physically feasible held-block scenes of November 22."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / "panda_two_destinations_20261122"
sys.path.insert(0, str(SOURCE))
import run as experiment
from confirm import stable_correct


def tower_ids(env, color):
    model = env.sim.model._model
    pile = [env.body_ids[c] for c in env.order[:env.order.index(color)]]
    return np.flatnonzero(np.isin(model.geom_bodyid, pile)), np.flatnonzero(np.isin(model.site_bodyid, pile))


def render_without_tower(env, geoms, sites):
    model = env.sim.model._model
    option = env.sim._render_context_offscreen.vopt
    assert option.geomgroup[5] == option.sitegroup[5] == 0
    previous_geoms = model.geom_group[geoms].copy()
    previous_sites = model.site_group[sites].copy()
    try:
        model.geom_group[geoms] = 5
        model.site_group[sites] = 5
        return experiment.render(env)
    finally:
        model.geom_group[geoms] = previous_geoms
        model.site_group[sites] = previous_sites


class ContactMonitor:
    """See contacts at physics frequency, ignoring contacts internal to the tower."""
    def __init__(self, env, color, geoms):
        self.pile = set(geoms.tolist())
        model = env.sim.model
        self.moving = {
            i for i in range(model.ngeom)
            if model.geom_bodyid[i] == env.body_ids[color]
            or (model.geom_id2name(i) or "").startswith(("robot0_", "gripper0_"))
        }
        self.first = None
        self.tick = 0
        self.env = env
        old = env._pre_action

        def pre_action(action, policy_step=False):
            self.check()
            return old(action, policy_step)

        env._pre_action = pre_action
        self.check()

    def check(self):
        if self.first is not None:
            return
        for c in self.env.sim.data.contact:
            if c.efc_address < 0:
                continue
            a, b = int(c.geom1), int(c.geom2)
            if (a in self.pile and b in self.moving) or (b in self.pile and a in self.moving):
                self.first = self.tick
                break


def run_branch(ctx, hidden, archive):
    env, obs, original, start_hash, _ = experiment.start(ctx)
    try:
        ep, color = ctx["ep"], ctx["color"]
        assert start_hash == archive["start_hash"]
        geoms, sites = tower_ids(env, color)
        assert len(geoms) >= env.order.index(color)
        sim_before = env.sim.get_state().flatten()
        missing = render_without_tower(env, geoms, sites)
        restored = experiment.render(env)
        assert np.array_equal(sim_before, env.sim.get_state().flatten())
        assert all(np.array_equal(a, b) for a, b in zip(original, restored))
        changed = [int(np.any(a != b, axis=2).sum()) for a, b in zip(original, missing)]
        first_render_change = [0 if count else None for count in changed]
        if hidden and ep == 50:
            Image.fromarray(np.vstack([np.hstack(original), np.hstack(missing)])).resize((768,768)).save(
                OUT / f"{ep:03}_{color}_render_check.jpg")

        trial = experiment.Trial(env, obs, color, "slot", None)
        axis = np.asarray(env.center) - trial.xy
        axis /= np.linalg.norm(axis)
        seed = experiment.base.META["seed"] + ep*10 + trial.k
        torch.manual_seed(seed)
        monitor = ContactMonitor(env, color, geoms)
        init_xyz = trial.pos(color).copy()
        noise_hashes = []
        for tick in range(1, experiment.HORIZON + 1):
            monitor.tick = tick
            index = (tick - 1) % 10
            if index == 0:
                if tick == 1:
                    frames = missing if hidden else original
                else:
                    frames = render_without_tower(env, geoms, sites) if hidden else experiment.render(env)
                    if hidden and None in first_render_change:
                        visible_now = experiment.render(env)
                        for camera, (a, b) in enumerate(zip(visible_now, frames)):
                            if first_render_change[camera] is None and np.any(a != b):
                                first_render_change[camera] = tick - 1
                base = experiment.base
                noise = base.model.model.sample_noise((1, 50, base.model.config.max_action_dim), "cuda")
                noise_hashes.append(base.digest([noise.cpu().numpy()]))
                chunk = base.predict(base.model, base.pre, base.post, frames, base.state_vector(trial.obs),
                                     base.prompts["slot"], noise)
            trial.step(np.clip(chunk[index], -1, 1))
            monitor.check()
            r = trial.steps[-1]
            r["inward_mm"] = float((np.array([r["x"], r["y"]]) - trial.xy) @ axis * 1000)
            if stable_correct(trial.steps) or (trial.first and tick >= trial.first["step"] + 20):
                break
        metrics = trial.result()
        metrics.update(correct=bool(stable_correct(trial.steps)), first_contact=monitor.first,
                       initial_xyz=init_xyz.tolist(), start_hash=start_hash, changed_pixels=changed,
                       first_render_change=first_render_change, seed=seed, noise_hashes=noise_hashes)
        if not hidden:
            prefix = min(len(metrics["trace"]), len(archive["trace"]))
            metrics["archive_length_matches"] = len(metrics["trace"]) == len(archive["trace"])
            metrics["archive_correct_matches"] = metrics["correct"] == archive["correct"]
            metrics["archive_trace_max_xyz_mm"] = max(
                np.linalg.norm([s[k]-a[k] for k in ("x","y","z")])*1000
                for s,a in zip(metrics["trace"][:prefix], archive["trace"][:prefix]))
        return metrics
    finally:
        env.close()


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--shard", type=int, default=0)
    args.add_argument("--shards", type=int, default=1)
    opt = args.parse_args()
    with (SOURCE / "paired.csv").open() as f:
        cases = [row for row in csv.DictReader(f) if row["eligible"] == "True"]
    assert len(cases) == 16
    for case in cases[opt.shard::opt.shards]:
        ep, color = int(case["ep"]), case["color"]
        path = OUT / f"{ep:03}_{color}.json"
        if path.exists():
            continue
        saved = json.loads((SOURCE / "clearance" / path.name).read_text())
        archive = next(b for b in saved["branches"] if b["goal"] == "slot" and b["kind"] == "policy")
        ctx = experiment.get_context(ep, color)
        branches = [run_branch(ctx, hidden, archive) for hidden in (False, True)]
        a, b = branches
        m = min(len(a["noise_hashes"]), len(b["noise_hashes"]))
        assert a["start_hash"] == b["start_hash"] and a["noise_hashes"][:m] == b["noise_hashes"][:m]
        assert a["changed_pixels"] == b["changed_pixels"]
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(ep=ep, color=color, visible=a, hidden=b), allow_nan=False))
        tmp.replace(path)
        print("PAIR", ep, color, "visible/hidden placed", a["correct"], b["correct"],
              "archive max mm", a["archive_trace_max_xyz_mm"], flush=True)


if __name__ == "__main__":
    main()
