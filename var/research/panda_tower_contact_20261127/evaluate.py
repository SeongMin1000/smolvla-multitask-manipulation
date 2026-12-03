"""Fork seven known blocked Panda slot rollouts with the tower still visible."""
import argparse
import json
from pathlib import Path
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
import torch

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent / "panda_tower_visibility_20261127"
sys.path.insert(0, str(OUT.parent / "panda_two_destinations_20261122"))
import run as experiment
from confirm import stable_correct


def geom_names(env, ids):
    model = env.sim.model
    return [model.geom_id2name(int(i)) or f"geom_{i}" for i in ids]


def collision_groups(env, color):
    """Classify Panda descendants, the carried block and blocks already in the pile."""
    model = env.sim.model
    root = model.body_name2id(env.robots[0].robot_model.root_body)
    robot = np.zeros(model.nbody, bool)
    robot[root] = True
    for b in range(root + 1, model.nbody):
        robot[b] = robot[model.body_parentid[b]]
    group = np.zeros(model.nbody, int)
    group[robot] = 1
    group[env.body_ids[color]] = 1
    for c in env.order[:env.order.index(color)]:
        group[env.body_ids[c]] = 2
    gg = group[model.geom_bodyid]
    assert any(s.startswith("gripper0_") for s in geom_names(env, np.flatnonzero(gg == 1)))
    return group, gg


def disable_tower_contacts(model, body_group, geom_group):
    # Each original type bit gets three copies, one per group. Affinities accept
    # other groups' copies exactly when this pair should still be allowed.
    width = int(np.bitwise_or.reduce(model.geom_contype | model.geom_conaffinity)).bit_length()
    assert 0 < width and 3 * width <= 30 and model.nflex == 0
    def pair_matrix():
        m = model.geom_contype[:, None] & model.geom_conaffinity[None, :]
        return (m | m.T) != 0
    before = pair_matrix()
    banned = np.outer(geom_group == 1, geom_group == 2)
    banned = banned | banned.T
    assert not np.any(banned[model.pair_geom1, model.pair_geom2])
    for group, ctype, affinity in ((geom_group, model.geom_contype, model.geom_conaffinity),
                                    (body_group, model.body_contype, model.body_conaffinity)):
        old = affinity.copy()
        ctype[:] = ctype << (width * group)
        affinity[:] = old
        affinity[group != 2] |= old[group != 2] << width
        affinity[group != 1] |= old[group != 1] << (2 * width)
    assert np.array_equal(pair_matrix(), before & ~banned)
    return int(np.triu(before & banned).sum())


class Contacts:
    def __init__(self, env, group):
        self.env, self.group = env, group
        self.tick, self.first_tick, self.first_pair = 0, None, None
        self.pairs = set()
        old = env._pre_action
        def monitor(action, policy_step=False):
            self.check()
            return old(action, policy_step)
        env._pre_action = monitor
        self.check()

    def check(self):
        for c in self.env.sim.data.contact:
            a, b = int(c.geom1), int(c.geom2)
            if c.efc_address < 0 or self.group[a] + self.group[b] != 3:
                continue
            pair = (a, b) if self.group[a] == 1 else (b, a)
            self.pairs.add(pair)
            if self.first_tick is None:
                self.first_tick = self.tick
                self.first_pair = geom_names(self.env, pair)


def branch(ctx, disable, archive, film):
    env, obs, original, start_hash, _ = experiment.start(ctx)
    try:
        ep, color = ctx["ep"], ctx["color"]
        assert start_hash == archive["start_hash"]
        bg, gg = collision_groups(env, color)
        removed = disable_tower_contacts(env.sim.model._model, bg, gg) if disable else 0
        initial = experiment.render(env)
        assert all(np.array_equal(a, b) for a, b in zip(original, initial))
        trial = experiment.Trial(env, obs, color, "slot", None)
        monitor = Contacts(env, gg)
        assert monitor.first_tick is None
        seed = experiment.base.META["seed"] + 10 * ep + trial.k
        assert seed == archive["seed"]
        torch.manual_seed(seed)
        noise_hashes = []
        frames_out = []
        for tick in range(1, experiment.HORIZON + 1):
            monitor.tick = tick
            offset = (tick - 1) % 10
            images = None
            if offset == 0:
                images = initial if tick == 1 else experiment.render(env)
                base = experiment.base
                noise = base.model.model.sample_noise((1, 50, base.model.config.max_action_dim), "cuda")
                noise_hashes.append(base.digest([noise.cpu().numpy()]))
                chunk = base.predict(base.model, base.pre, base.post, images, base.state_vector(trial.obs),
                                     base.prompts["slot"], noise)
            if film and (tick-1) % 4 == 0:
                frames_out.append(np.vstack([im[::2,::2] for im in images or experiment.render(env)]))
            trial.step(np.clip(chunk[offset], -1, 1))
            monitor.check()
            trial.steps[-1]["on_table"] = bool(env.check_contact(env.blocks[color], "table_collision"))
            if stable_correct(trial.steps) or (trial.first and tick >= trial.first["step"] + 20):
                break
        result = trial.result()
        n = min(len(noise_hashes),len(archive["noise_hashes"]))
        assert noise_hashes[:n] == archive["noise_hashes"][:n]
        if disable:
            assert removed and monitor.first_tick is None
        result.update(correct=bool(stable_correct(trial.steps)), first_contact=monitor.first_tick,
                      first_contact_geoms=monitor.first_pair, contacted_geoms=[geom_names(env,p) for p in sorted(monitor.pairs)],
                      filtered_geom_pairs=removed, start_hash=start_hash, seed=seed, noise_hashes=noise_hashes)
        result["reached_5mm_while_held"] = any(r["held"] and r["xy_mm"] <= 20 and abs(r["dz_mm"]) <= 5 for r in trial.steps)
        result["block_table_near_goal"] = any(r["on_table"] and r["xy_mm"] <= 20 for r in trial.steps)
        return result, frames_out
    finally:
        env.close()


def movie(path, arms):
    with imageio.get_writer(path, fps=5, codec="libx264", macro_block_size=1) as writer:
        for i in range(max(map(len,arms))):
            frame = Image.fromarray(np.hstack([a[min(i,len(a)-1)] for a in arms]))
            pen = ImageDraw.Draw(frame)
            for k, title in enumerate(("Contact ON","Contact OFF")):
                label = title + (" | stopped" if i >= len(arms[k]) else f" | {i/5:.1f}s")
                pen.rectangle((k*256,0,k*256+130,20),fill="black")
                pen.text((k*256+4,3),label,fill="white")
            writer.append_data(np.asarray(frame))


def compare(ep, color):
    path = OUT / f"{ep:03}_{color}.json"
    if path.exists():
        return
    archive = json.loads((PREVIOUS / path.name).read_text())["visible"]
    assert not archive["opened_at_goal"] and not archive["correct"] and archive["first_contact"]
    ctx = experiment.get_context(ep, color)
    film = ep in (50, 79)
    on, on_video = branch(ctx, False, archive, film)
    off, off_video = branch(ctx, True, archive, film)
    assert on["start_hash"] == off["start_hash"]
    n = min(len(on["noise_hashes"]),len(off["noise_hashes"]))
    assert on["noise_hashes"][:n] == off["noise_hashes"][:n]
    def path_delta(a, b):
        return max(float(np.linalg.norm([x[k]-y[k] for k in ("x","y","z")])*1000) for x,y in zip(a,b))
    assert on["first_contact"] and not off["first_contact"]
    pre = on["first_contact"] - 1
    assert pre > 0 and len(off["trace"]) >= pre
    info = dict(ep=ep,color=color,on=on,off=off,
                archive_max_mm=path_delta(archive["trace"],on["trace"]),
                precontact_max_mm=path_delta(on["trace"][:pre],off["trace"][:pre]),
                archive_first_contact=archive["first_contact"])
    if film:
        movie(path.with_suffix(".mp4"), [on_video, off_video])
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info,allow_nan=False))
    tmp.replace(path)
    print("PAIR", ep, color, "open", on["opened_at_goal"], off["opened_at_goal"],
          "placed", on["correct"], off["correct"], "first contact",on["first_contact_geoms"],
          "pre-contact delta mm", info["precontact_max_mm"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard",type=int,choices=(0,1),required=True)
    cases = json.loads((PREVIOUS/"summary.json").read_text())["contact_without_opening_in_both"]["cases"]
    assert len(cases) == 7
    for ep,color in cases[parser.parse_args().shard::2]:
        compare(ep, color)
