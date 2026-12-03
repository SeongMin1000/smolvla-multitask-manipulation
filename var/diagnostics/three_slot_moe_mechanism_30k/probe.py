"""Intervene only on the 30k MoE router decisions at the common descent branch."""
import csv
import hashlib
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from lerobot.grad_project.simulation.three_slot_experiment import (
    PROMPTS, SLOTS, ThreeSlots, expert, layouts, state_vector,
)
from lerobot.grad_project.training.train_three_slot_off import load_hybrid_checkpoint
from lerobot.policies.factory import make_pre_post_processors

RUNS = Path("var/custom_goal_pair")
HERE = Path(__file__).resolve().parent


def reference(layout):
    samples = {}
    fingerprints = []
    for slot in SLOTS:
        env = ThreeSlots(layout)
        try:
            obs = env.start()
            commands = []
            for phase, action in expert(env, slot):
                if phase == "branch":
                    if len(commands) in (0, 32):
                        state, images = state_vector(obs), env.images()
                        if not commands:
                            fingerprints.append(hashlib.sha256(
                                state.tobytes() + b"".join(im.tobytes() for im in images)
                            ).hexdigest())
                        samples[slot,len(commands)] = (state, images)
                    commands.append(action.copy())
                    if len(commands) == 42:
                        break
                obs, *_ = env.step(action)
            assert len(commands) == 42
            for offset in (0, 32):
                samples[slot,offset] += (np.asarray(commands)[offset:offset+10,1],)
        finally:
            env.close()
    assert len(set(fingerprints)) == 1, fingerprints
    return samples


def load(path):
    policy = load_hybrid_checkpoint(path)
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(path),
                                         preprocessor_overrides={"device_processor": {"device": "cuda"}})
    return policy, pre, post


def infer(model, batch, noise, record=False, force=None, return_batch=False):
    policy, pre, post = model
    history = []
    with ExitStack() as hooks:
        if record or force is not None:
            for layer_idx, layer in enumerate(policy.model.vlm_with_expert.lm_expert.layers):
                choices = []
                history.append(choices)

                def hook(module, args, scores, layer_idx=layer_idx, choices=choices):
                    if force is None:
                        choices.append(scores.argmax(-1).detach())
                        return
                    ids = force[layer_idx][len(choices)]
                    choices.append(ids)
                    return torch.zeros_like(scores).scatter_(1, ids[:, None], 1)

                hooks.enter_context(layer.mlp.router.register_forward_hook(hook))
        pred = policy.predict_action_chunk(pre(dict(batch)), noise=noise.clone())
        result = post(pred).detach().cpu().numpy()
        if not return_batch:
            result = result[0]
    if force is not None:
        assert [len(h) for h in history] == [len(h) for h in force]
    return result, history


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    vanilla = load(RUNS / "three_slot_off_30000/checkpoints/030000")
    moe = load(RUNS / "three_slot_moe_eq11_30k_20261125/model/checkpoints/030000")
    config = moe[0].config
    with (HERE / "paired_branch.csv").open("w") as stream:
        writer = None
        for lid, layout in layouts("eval", 25, 5):
            samples = reference(layout)
            rng = torch.Generator(device="cuda").manual_seed(271828 + lid)
            noise = torch.randn((1, config.chunk_size, config.max_action_dim), generator=rng, device="cuda")
            for offset in (0, 32):
                for slot, donor in (("left", "right"), ("right", "left")):
                    state, images, demo = samples[slot,offset]
                    scene = {"observation.state": torch.from_numpy(state)[None]}
                    for k, image in enumerate(images, 1):
                        scene[f"observation.images.camera{k}"] = torch.from_numpy(image).permute(2, 0, 1)[None].float()/255
                    batch = dict(scene, task=[PROMPTS[slot]])
                    dense, _ = infer(vanilla, batch, noise)
                    native, routes = infer(moe, batch, noise, record=True)
                    _, opposite = infer(moe, dict(scene, task=[PROMPTS[donor]]), noise, record=True)
                    forced, _ = infer(moe, batch, noise, force=opposite)
                    if lid == 5:
                        replay, _ = infer(moe, batch, noise, force=routes)
                        np.testing.assert_allclose(replay, native, rtol=0, atol=1e-6)
                        print("route tensor per layer", torch.stack(routes[0]).shape, flush=True)
                    changed = torch.stack([torch.stack(a) != torch.stack(b)
                                           for a,b in zip(routes, opposite, strict=True)])
                    row = dict(layout_id=lid, task=slot, branch_step=offset,
                               routing_diff=changed.float().mean().item(), reference_y=demo.mean())
                    for name, chunk in (("vanilla", dense), ("moe", native), ("opposite_route", forced)):
                        y = chunk[:10, 1]
                        row[name + "_y"] = y.mean()
                        row[name + "_y_mae"] = np.abs(y - demo).mean()
                    row["route_intervention_y_abs_delta"] = np.abs(forced[:10, 1]-native[:10, 1]).mean()
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
            stream.flush()
            print("finished", lid, flush=True)


if __name__ == "__main__":
    main()
