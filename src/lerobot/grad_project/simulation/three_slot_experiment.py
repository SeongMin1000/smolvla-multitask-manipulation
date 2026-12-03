"""Collect paired three-slot demonstrations, export LeRobot data, or compare two checkpoints.

Example: python -m lerobot.grad_project.simulation.three_slot_experiment --help
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from lerobot.grad_project.simulation.collect_custom_goal_pair import state_vector
from lerobot.grad_project.simulation.panda_three_slots import (
    CAMERAS, HZ, PROMPTS, SLOTS, RolloutLog, ThreeSlots, expert, layouts,
)

PHASES = ("approach", "descend_grasp", "close", "lift", "transport", "branch", "release_rise", "return")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


class EpisodeWriter:
    """Save pre-action observations incrementally, keeping image memory bounded."""
    def __init__(self, group, size, image_compression="lzf"):
        self.group = group
        self.count = 0
        for name, shape, dtype in [
            ("action", (7,), "f4"), ("state", (8,), "f4"), ("phase", (), "u1"),
            ("block_xyz", (3,), "f8"), *((c, (size, size, 3), "u1") for c in CAMERAS)
        ]:
            image = name in CAMERAS
            group.create_dataset(name, shape=(0, *shape), maxshape=(None, *shape), dtype=dtype,
                                 chunks=(1 if image else 128, *shape), compression=image_compression if image else None,
                                 compression_opts=1 if image and image_compression == "gzip" else None)

    def add(self, phase, state, images, action, pos):
        values = dict(zip(CAMERAS, images, strict=True))
        values.update(phase=PHASES.index(phase), state=state, action=action, block_xyz=pos)
        for key, value in values.items():
            ds = self.group[key]
            ds.resize(self.count+1, axis=0)
            ds[self.count] = value
        self.count += 1


def scripted(layout, slot, size, group=None, image_compression="lzf"):
    env = ThreeSlots(layout, size, render=group is not None)
    try:
        obs = env.start()
        log = RolloutLog(env, slot)
        writer = EpisodeWriter(group, size, image_compression) if group is not None else None
        prefix = hashlib.sha256()
        branch_frame = None
        for phase, action in expert(env, slot):
            pos = env.position()
            state = state_vector(obs)
            images = env.images() if writer else []
            if phase == "branch" and branch_frame is None:
                branch_frame = log.steps
                hover_xy_mm = float(1000*np.linalg.norm(pos[:2]-env.center))
                for array in (state, *images):
                    prefix.update(array.tobytes())
            if branch_frame is None:
                for array in (state, action, pos, *images):
                    prefix.update(array.tobytes())
            if writer:
                writer.add(phase, state, images, action, pos)
            obs, *_ = env.step(action)
            log.update()
        result = dict(**log.result(), prefix_sha256=prefix.hexdigest(), branch_frame=branch_frame,
                      branch_xy_error_mm=hover_xy_mm)
        if group is not None:
            group.attrs["record"] = json.dumps(result)
        return result
    finally:
        env.close()


def collect_or_check(args):
    collect = args.command == "collect"
    split = "train" if collect else "eval"
    rows = []
    for i, layout in layouts(split, args.layouts, args.offset):
        # A published HDF5 always contains a complete, successful matched triplet.
        with TemporaryDirectory(dir=args.output) as temp:
            path = Path(temp)/f"layout_{i:05d}.h5"
            if collect:
                with h5py.File(path, "w") as f:
                    f.attrs.update(layout=json.dumps(asdict(layout)), split=split, layout_id=i, fps=HZ,
                                   phases=json.dumps(PHASES), image_size=args.image_size)
                    codec = getattr(args, "image_compression", "lzf")
                    triplet = [scripted(layout, s, args.image_size, f.create_group(s), codec) for s in SLOTS]
            else:
                triplet = [scripted(layout, s, args.image_size) for s in SLOTS]
            if len({(r["prefix_sha256"], r["branch_frame"]) for r in triplet}) != 1:
                raise RuntimeError(f"Task information changed the shared prefix at layout {i}")
            for r in triplet:
                r.update(layout_id=i, split=split, **asdict(layout))
            if collect:
                if not all(r["success"] and r["branch_xy_error_mm"] < 8 for r in triplet):
                    write_json(args.output/"failed_triplet.json", triplet)
                    raise RuntimeError(f"Rejected triplet {i}; see failed_triplet.json")
                path.rename(args.output/path.name)
            rows.extend(triplet)
        print(split, i, [r["success"] for r in triplet], flush=True)
    report(args.output, rows)


def report(directory, rows):
    with (directory/"episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (tuple, list)) else v for k, v in row.items()})
    summary = {}
    for slot in SLOTS:
        sample = [r for r in rows if r["task"] == slot]
        if not sample:
            continue
        summary[slot] = dict(n=len(sample), success_rate=np.mean([r["success"] for r in sample]),
                             placement_rate=np.mean([r["placed"] for r in sample]),
                             mean_distance_mm=np.mean([r["distance_mm"] for r in sample]),
                             mean_signed_lateral_mm=np.mean([r["lateral_mm"] for r in sample]),
                             failures=dict(Counter(r["failure"] for r in sample if not r["success"])),
                             destinations=dict(Counter(r["actual_slot"] or "unassigned" for r in sample)))
        if slot in ("left", "right"):
            # Positive points toward the middle cell. Keep misses in placement_rate
            # and measure sub-cell bias only among blocks settled in the correct cell.
            direction = 1 if slot == "left" else -1
            inward = [direction * r["lateral_mm"] for r in sample if r["placed"]]
            summary[slot]["placed_count"] = len(inward)
            summary[slot]["mean_inward_mm_among_placed"] = float(np.mean(inward)) if inward else None
            summary[slot]["inward_ge10mm_count_among_placed"] = sum(error >= 10 for error in inward)
    write_json(directory/"summary.json", summary)


def export(args):
    from lerobot.configs import VideoEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    with (args.source/"episodes.csv").open() as f:
        records = list(csv.DictReader(f))
    ids = sorted({int(r["layout_id"]) for r in records})
    if len(records) != len(ids)*3 or not all(r["split"] == "train" and r["success"] == "True" for r in records):
        raise ValueError("Expected completed training triplets")
    with h5py.File(args.source/f"layout_{ids[0]:05d}.h5") as f:
        size = int(f.attrs["image_size"])
    features = {"observation.state": dict(dtype="float32", shape=(8,), names=["x","y","z","rx","ry","rz","jaw1","jaw2"]),
                "action": dict(dtype="float32", shape=(7,), names=["dx","dy","dz","drx","dry","drz","grip"])}
    for i in (1, 2):
        features[f"observation.images.camera{i}"] = dict(dtype="video", shape=(size,size,3), names=["height","width","channels"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        root = Path(temp)/"dataset"
        kw = dict(repo_id=args.repo_id, root=root, fps=HZ, features=features, robot_type="panda",
                  streaming_encoding=True, encoder_threads=2,
                  camera_encoder=VideoEncoderConfig(vcodec="h264", pix_fmt="yuv444p", crf=0, preset="fast"))
        ds = LeRobotDataset.create(**kw)
        index = []
        try:
            for lid in ids:
                with h5py.File(args.source/f"layout_{lid:05d}.h5") as f:
                    if f.attrs["split"] != "train" or f.attrs["image_size"] != size:
                        raise ValueError("Mixed split or resolution")
                    for slot in SLOTS:
                        g = f[slot]
                        for j in range(len(g["action"])):
                            ds.add_frame({"task":PROMPTS[slot], "observation.state":g["state"][j],
                                          "action":g["action"][j], **{f"observation.images.camera{k}":g[cam][j]
                                          for k,cam in enumerate(CAMERAS, 1)}})
                        ds.save_episode()
                        index.append(dict(episode_index=len(index), layout_id=lid, task=slot,
                                          branch_frame=json.loads(g.attrs["record"])["branch_frame"]))
        finally:
            ds.finalize()
        write_json(root/"meta/three_slot_layouts.json", index)
        root.rename(args.output)


def evaluate_checkpoint(args, tag, checkpoint, *, select_episode=None, make_env=None, on_episode=None):
    """Optional filming callbacks use the same inference, reset and scoring as evaluation."""
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    if (Path(checkpoint)/"hybrid.json").is_file():
        from lerobot.grad_project.training.train_three_slot_off import load_hybrid_checkpoint
        policy = load_hybrid_checkpoint(checkpoint).to(args.device).eval()
    else:
        policy = SmolVLAPolicy.from_pretrained(str(checkpoint)).to(args.device).eval()
    from lerobot.grad_project.training import three_slot_goal_xy as goal_xy
    readout = goal_xy.load_readout(checkpoint, args.device)
    if args.replan > policy.config.chunk_size:
        raise ValueError("Replan interval exceeds checkpoint chunk length")
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(checkpoint),
                                         preprocessor_overrides={"device_processor":{"device":args.device}})
    directory = args.output/tag
    directory.mkdir()
    rows = []
    board_center = getattr(args, "eval_board_center", None)
    for i, layout in layouts("eval", args.layouts, args.offset):
        if board_center is not None:
            layout = replace(layout, center=tuple(board_center))
        first = len(rows)
        for slot in SLOTS:
            if select_episode is not None and not select_episode(i, slot):
                continue
            env = (make_env or ThreeSlots)(layout, args.image_size)
            try:
                seed = 271828+i
                torch.manual_seed(seed)
                obs = env.start()
                policy.reset()
                log = RolloutLog(env, slot)
                queue = iter(())
                xy_errors_mm = []
                for step in range(args.horizon):
                    action = next(queue, None)
                    if action is None:
                        state, images = state_vector(obs), env.images()
                        if step == 0:
                            initial = hashlib.sha256(state.tobytes()+b"".join(im.tobytes() for im in images)).hexdigest()
                        batch = {"observation.state":torch.from_numpy(state)[None], "task":[PROMPTS[slot]]}
                        for k, im in enumerate(images, 1):
                            batch[f"observation.images.camera{k}"] = torch.from_numpy(im).permute(2,0,1)[None].float()/255
                        with torch.inference_mode():
                            inputs = pre(batch)
                            if readout is None:
                                predicted = policy.predict_action_chunk(inputs)
                            else:
                                predicted, xy = readout.run(policy, inputs, policy.predict_action_chunk)
                                center_m = xy.float() * goal_xy.SCALE_M + xy.new_tensor(goal_xy.ORIGIN)
                                error_m = torch.linalg.vector_norm(center_m - xy.new_tensor(layout.center))
                                xy_errors_mm.append(1000 * error_m.item())
                            chunks = post(predicted)[0].detach().cpu().numpy()
                        if chunks.ndim != 2 or chunks.shape[1] != 7 or not np.isfinite(chunks).all():
                            raise ValueError("Checkpoint must produce finite 7-D Panda OSC actions")
                        queue = iter(chunks[:args.replan])
                        action = next(queue)
                    obs, *_ = env.step(np.clip(action,-1,1))
                    log.update()
                    result = log.result()
                    if result["success"]:
                        break
                if xy_errors_mm:
                    result.update(goal_xy_initial_error_mm=xy_errors_mm[0],
                                  goal_xy_mean_error_mm=float(np.mean(xy_errors_mm)))
                rows.append(dict(**result, layout_id=i, seed=seed, initial_sha256=initial, **asdict(layout)))
                if on_episode is not None:
                    on_episode(rows[-1], env)
            finally:
                env.close()
        if len(rows) > first:
            print(tag, i, [r["success"] for r in rows[first:]], flush=True)
    if not rows:
        raise ValueError("No evaluation episodes were selected")
    report(directory, rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["collect", "check-expert", "compare", "export"]:
        sub = commands.add_parser(name)
        sub.add_argument("--output", required=True, type=Path)
        if name == "export":
            sub.add_argument("--source", required=True, type=Path)
            sub.add_argument("--repo-id", default="local/panda_three_slots")
            continue
        if name == "collect":
            sub.add_argument("--image-compression", choices=("lzf", "gzip"), default="lzf")
        sub.add_argument("--layouts", type=int, default=1, help="Number of matched layouts (three episodes each)")
        sub.add_argument("--offset", type=int, default=0)
        sub.add_argument("--image-size", type=int, default=512)
        if name == "compare":
            sub.add_argument("--eval-board-center", type=float, nargs=2, metavar=("X", "Y"))
            sub.add_argument("--off", type=Path, required=True)
            sub.add_argument("--on", type=Path, required=True)
            sub.add_argument("--device", default="cuda")
            sub.add_argument("--horizon", type=int, default=500)
            sub.add_argument("--replan", type=int, default=10)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    if args.command == "export":
        export(args)
        return
    if args.image_size < 1 or args.layouts < 1 or args.offset < 0:
        parser.error("Invalid layout count, offset or resolution")
    if args.command == "compare" and (min(args.horizon,args.replan) < 1 or not all(p.is_dir() for p in (args.off,args.on))):
        parser.error("Supply two local checkpoint directories and positive horizon/replan")
    args.output.mkdir(parents=True)
    write_json(args.output/"options.json", {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    if args.command != "compare":
        collect_or_check(args)
        return
    off = evaluate_checkpoint(args,"off",args.off)
    on = evaluate_checkpoint(args,"on",args.on)
    pairs = []
    for before, after in zip(off,on,strict=True):
        if any(before[k] != after[k] for k in ("initial_sha256","seed","layout_id","task")):
            raise RuntimeError("Unpaired ON/OFF rollout")
        pairs.append(dict(task=before["task"], layout_id=before["layout_id"], off=before["success"],
                          on=after["success"], on_minus_off_mm=after["distance_mm"]-before["distance_mm"]))
    write_json(args.output/"paired.json", pairs)


if __name__ == "__main__":
    main()
