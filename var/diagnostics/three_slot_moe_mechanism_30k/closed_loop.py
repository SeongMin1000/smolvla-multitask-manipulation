"""Matched, held-out hover-to-release intervention on a frozen 30k checkpoint."""
import csv
import hashlib
from contextlib import ExitStack

import numpy as np
import torch

from probe import HERE, RUNS, PROMPTS, ThreeSlots, expert, infer, layouts, load, state_vector
from lerobot.grad_project.simulation.panda_three_slots import RolloutLog


TASKS = ("left", "right")
HORIZON = 500
REPLAN = 10


class Trial:
    def __init__(self, env, task):
        self.env = env
        self.obs = env.start()
        self.log = RolloutLog(env, task)
        self.prefix = 0
        for phase, action in expert(env, task):
            if phase == "branch":
                break
            self.obs, *_ = env.step(action)
            self.log.update()
            self.prefix += 1
        assert phase == "branch" and self.log.lifted and env._check_grasp(env.robots[0].gripper, env.block)
        self.fingerprints = self.fingerprint()
        self.steps = 0
        self.stable_frames = 0
        self.done = False
        self.first_release_step = None

    def fingerprint(self):
        data = self.env.sim.data
        values = [self.env.sim.get_state().flatten(), data.qacc_warmstart, data.ctrl,
                  self.env.robots[0].controller.goal_pos, self.env.robots[0].controller.goal_ori,
                  self.env.position(), state_vector(self.obs), *self.env.images()]
        return hashlib.sha256(b"".join(np.asarray(value).tobytes() for value in values)).hexdigest()

    def advance(self, action):
        if self.done:
            return
        before = self.env.position()
        self.obs, *_ = self.env.step(np.clip(action, -1, 1))
        self.steps += 1
        self.log.update()
        if self.log.released and self.first_release_step is None:
            self.first_release_step = self.steps
        steady = self.log.released and np.linalg.norm(self.env.position() - before) < .001
        self.stable_frames = self.stable_frames + 1 if steady else 0
        self.done = self.stable_frames >= 10 or self.steps + self.prefix >= HORIZON

    def result(self, lid, mode):
        res = self.log.result()
        inward = res["lateral_mm"] * (1 if self.log.slot == "left" else -1)
        return dict(layout_id=lid, task=self.log.slot, mode=mode, seed=271828+lid,
                    start_sha256=self.fingerprints, prefix_steps=self.prefix, post_hover_steps=self.steps,
                    release_step=self.first_release_step, stable_release=self.stable_frames >= 10,
                    placed=res["placed"], actual_slot=res["actual_slot"], xy_mm=res["xy_error_mm"],
                    lateral_mm=res["lateral_mm"], inward_mm=inward, final_z_m=res["final_xyz"][2])


def observations(trials):
    scene = {"observation.state": torch.from_numpy(np.stack([state_vector(t.obs) for t in trials]))}
    for i, images in enumerate(zip(*(t.env.images() for t in trials), strict=True), 1):
        scene[f"observation.images.camera{i}"] = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float()/255
    return scene


def evaluate_layout(model, lid, layout):
    policy = model[0]
    assert policy.config.n_obs_steps == 1
    policy.reset()
    prompts = [PROMPTS[slot] for slot in TASKS]
    rng = torch.Generator(device="cuda").manual_seed(271828 + lid)
    with ExitStack() as cleanup:
        groups = {}
        for mode in ("normal", "swapped"):
            groups[mode] = []
            for task in TASKS:
                env = ThreeSlots(layout)
                cleanup.callback(env.close)
                groups[mode].append(Trial(env, task))
        trials = groups["normal"] + groups["swapped"]
        assert len({t.fingerprints for t in trials}) == 1
        index = 0
        while not all(t.done for t in trials):
            noise = torch.randn((1, policy.config.chunk_size, policy.config.max_action_dim),
                                generator=rng, device="cuda").repeat(2, 1, 1)
            scenes = {mode: observations(group) for mode, group in groups.items()}
            normal, _ = infer(model, dict(scenes["normal"], task=prompts), noise, return_batch=True)
            _, donor = infer(model, dict(scenes["swapped"], task=prompts[::-1]), noise, record=True, return_batch=True)
            swapped, _ = infer(model, dict(scenes["swapped"], task=prompts), noise, force=donor, return_batch=True)
            if index == 0:
                own, own_routes = infer(model, dict(scenes["swapped"], task=prompts), noise, record=True, return_batch=True)
                replay, _ = infer(model, dict(scenes["swapped"], task=prompts), noise, force=own_routes, return_batch=True)
                for control in (own, replay):
                    np.testing.assert_allclose(control, normal, atol=1e-6, rtol=4e-6)
                    np.testing.assert_allclose(control[:, :REPLAN, 1], normal[:, :REPLAN, 1], atol=1e-6, rtol=0)
                assert any(not torch.equal(a[0], b[0]) for a,b in zip(own_routes, donor, strict=True))
            for group, chunks in ((groups["normal"], normal), (groups["swapped"], swapped)):
                assert chunks.shape == (2, 50, 7) and np.isfinite(chunks).all()
                for t, chunk in zip(group, chunks, strict=True):
                    for action in chunk[:REPLAN]:
                        t.advance(action)
            index += 1
        return [t.result(lid, mode) for mode, group in groups.items() for t in group]


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    model = load(RUNS / "three_slot_moe_eq11_30k_20261125/model/checkpoints/030000")
    csv_path = HERE / "closed_loop_release.csv"
    previous = list(csv.DictReader(csv_path.open())) if csv_path.exists() else []
    for lid, layout in layouts("eval", 25, 5):
        existing = [(r["mode"],r["task"]) for r in previous if int(r["layout_id"]) == lid]
        if existing:
            assert sorted(existing) == sorted((mode,task) for mode in ("normal","swapped") for task in TASKS)
            continue
        records = evaluate_layout(model, lid, layout)
        with csv_path.open("a") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0])
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerows(records)
        print("layout", lid, [(r["mode"],r["task"],r["post_hover_steps"],r["placed"]) for r in records], flush=True)


if __name__ == "__main__":
    main()
