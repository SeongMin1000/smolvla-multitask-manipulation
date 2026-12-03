"""Paired left-only/joint completions from naturally generated held-block branch states."""
import argparse
import csv
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from lerobot.grad_project.simulation.three_slot_experiment import PROMPTS, RolloutLog, ThreeSlots, layouts, state_vector
from lerobot.grad_project.training.train_three_slot_off import load_hybrid_checkpoint
from lerobot.policies.factory import make_pre_post_processors

HERE = Path(__file__).resolve().parent
TRACE = HERE.parent / "three_slot_left_phase_trace"
RUNS = Path("var/custom_goal_pair")
MODELS = {"single": "three_slot_single_left_30k_seed42", "joint": "three_slot_off_30000"}
HORIZON = 500
REPLAN = 10


def load(folder):
    path = RUNS / folder / "checkpoints/030000"
    policy = load_hybrid_checkpoint(path)
    assert policy.config.n_obs_steps == 1 and policy.config.chunk_size == 50
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(path),
                                         preprocessor_overrides={"device_processor": {"device": "cuda"}})
    return policy, pre, post


def predict(model, lane, noise=None):
    policy, pre, post = model
    batch = {"observation.state": torch.from_numpy(state_vector(lane.obs))[None], "task": [PROMPTS["left"]]}
    for i, image in enumerate(lane.env.images(), 1):
        batch[f"observation.images.camera{i}"] = torch.from_numpy(image).permute(2,0,1)[None].float()/255
    pred = policy.predict_action_chunk(pre(batch), noise=None if noise is None else noise.clone())
    actions = post(pred)[0].detach().cpu().numpy()
    assert actions.shape == (50,7) and np.isfinite(actions).all()
    return np.clip(actions, -1, 1)


class Lane:
    def __init__(self, env):
        self.env = env
        self.obs = env.start()
        self.log = RolloutLog(env, "left")
        self.touchdown = None
        self.release = None
        self.done = False

    def fingerprint(self):
        data = self.env.sim.data
        robot = self.env.robots[0]
        pieces = [self.env.sim.get_state().flatten(), data.qacc_warmstart, data.ctrl,
                  robot.controller.goal_pos, robot.controller.goal_ori, robot.gripper.current_action,
                  state_vector(self.obs), *self.env.images()]
        return hashlib.sha256(b"".join(np.asarray(item).tobytes() for item in pieces)).hexdigest()

    def event(self):
        xy = 1000 * (self.env.position()[:2]-self.env.targets[0])
        return dict(step=self.log.steps, dx_mm=xy[0], inward_mm=xy[1],
                    xy_mm=np.linalg.norm(xy), cell=self.log.last_cell)

    def advance(self, action, score=False):
        self.obs, *_ = self.env.step(action)
        self.log.update()
        if not score:
            return
        if self.touchdown is None and self.env.check_contact(self.env.block, "table_collision"):
            self.touchdown = self.event()
        if self.release is None and self.log.released:
            self.release = self.event()
        self.done = self.log.steps >= HORIZON or bool(self.log.result()["success"])


@torch.inference_mode()
def pair(models, layout, lid, prefix, ref):
    # Twin environments receive the very same clipped control history, including
    # motor/controller dynamics. Verify camera, observations and physics at handoff.
    with ExitStack() as stack:
        lanes = {}
        for label in models:
            env = ThreeSlots(layout)
            stack.callback(env.close)
            lanes[label] = Lane(env)
        transport = lanes[prefix]
        for policy, _, _ in models.values():
            policy.reset()
        torch.manual_seed(271828 + lid)
        height = float(ref["expert_hover_height_mm"])
        previous = 1000 * (transport.env.position()[2] - transport.env.board)
        peak = previous
        for i in range(HORIZON):
            if i % REPLAN == 0:
                commands = predict(models[prefix], transport)
            for lane in lanes.values():
                lane.advance(commands[i % REPLAN])
            current = 1000 * (transport.env.position()[2] - transport.env.board)
            peak = max(peak, current)
            if transport.log.lifted and transport.log.released:
                raise RuntimeError(f"Premature release before handoff: {lid}/{prefix}")
            if (previous > height >= current and peak >= height+5 and
                    transport.env._check_grasp(transport.env.robots[0].gripper, transport.env.block)):
                break
            previous = current
        else:
            raise RuntimeError(f"No held descending crossing: {lid}/{prefix}")
        digests = [l.fingerprint() for l in lanes.values()]
        assert len(set(digests)) == 1, (lid, prefix, digests)
        cut = transport.log.steps
        seed = 902100 + lid
        rng = torch.Generator(device="cuda").manual_seed(seed)
        for policy, _, _ in models.values():
            policy.reset()
        cfg = models["single"][0].config
        assert all(m[0].config.max_action_dim == cfg.max_action_dim for m in models.values())
        while not all(l.done for l in lanes.values()):
            noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=rng, device="cuda")
            for suffix, lane in lanes.items():
                if lane.done:
                    continue
                actions = predict(models[suffix], lane, noise)
                for action in actions[:REPLAN]:
                    lane.advance(action, score=True)
                    if lane.done:
                        break
        outcomes = {}
        for suffix, lane in lanes.items():
            result = lane.log.result()
            outcomes[suffix] = dict(touchdown=lane.touchdown, release=lane.release, steps=result["steps"],
                                    placed=bool(result["placed"]), success=bool(result["success"]),
                                    final_inward_mm=result["lateral_mm"], failure=result["failure"])
        return dict(layout_id=lid, prefix=prefix, start_sha256=digests[0], twin_sha256=digests[1],
                    lane_sha256=dict(zip(lanes, digests, strict=True)),
                    cut_step=cut, previous_trace_cut=int(ref["hover_step"]),
                    height_mm=current, reference_height_mm=height, seed=seed, outcomes=outcomes)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--worker", type=int, choices=(0,1), required=True)
    worker = cli.parse_args().worker
    torch.set_num_threads(2)
    out = HERE / "pairs"
    out.mkdir(exist_ok=True)
    with (TRACE / "phase_events.csv").open() as stream:
        references = {(int(r["layout_id"]),r["model"]):r for r in csv.DictReader(stream)}
    models = {name:load(folder) for name,folder in MODELS.items()}
    for index, (lid, layout) in enumerate(layouts("eval",25,5)):
        if index % 2 != worker:
            continue
        for prefix in MODELS:
            dest = out / f"{lid:02d}_{prefix}.json"
            if dest.exists():
                continue
            result = pair(models, layout, lid, prefix, references[lid,prefix])
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(result,allow_nan=False) + "\n")
            tmp.replace(dest)
            print(lid,prefix,result["cut_step"],[(k,v["placed"]) for k,v in result["outcomes"].items()],flush=True)


if __name__ == "__main__":
    main()
