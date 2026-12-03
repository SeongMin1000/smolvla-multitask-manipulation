"""Validate native source data, make episode splits, and cache the LIBERO-90 pair."""

import hashlib
import json

import h5py
import imageio.v2 as imageio
import numpy as np

from lerobot.grad_project.training.libero_pair_data import ROOT


def main():
    tasks = json.loads((ROOT / "tasks.json").read_text())
    source = json.loads((ROOT / "source.json").read_text())
    cache = ROOT / "cache"
    preview = ROOT / "preview"
    cache.mkdir(exist_ok=True)
    preview.mkdir(exist_ok=True)
    manifest = {
        "source": source, "seed": 20261116, "fps": 20, "tasks": [],
        "image_transform": "rotate both raw OpenGL camera images 180 degrees, same as LiberoProcessorStep",
        "action": "unchanged native relative OSC_POSE 7D actions; no resampling or relabelling",
        "state": "ee_states (position+axis-angle) concatenated with gripper_states",
        "normalization": "shared across models, computed from train episodes of both tasks only",
        "language": "official benchmark filename-derived instruction, used identically at train and eval",
        "bddl_language_note": "Stack BDDL text says front but official benchmark prompt and success predicate target back bowl (bowl_3).",
    }
    all_train_states = []
    all_train_actions = []
    html = ['<!doctype html><meta charset="utf-8"><title>LIBERO-90 pair</title>',
            '<style>body{background:#182027;color:#eee;font-family:sans-serif;margin:30px}video{max-width:100%}</style>',
            '<h1>LIBERO-90 접시 / 적층 작업</h1><p>공개 원본 시연. 왼쪽 외부 카메라, 오른쪽 손목 카메라.</p>']
    for key, task in zip(("A", "B"), tasks, strict=True):
        path = ROOT / "raw/libero_90" / (task["name"] + "_demo.hdf5")
        sha = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
        with h5py.File(path, "r") as f:
            group = f["data"]
            env = json.loads(group.attrs["env_args"])["env_kwargs"]
            assert env["control_freq"] == 20 and env["controller_configs"]["control_delta"]
            demos = sorted(group.keys(), key=lambda k: int(k.split("_")[-1]))
            assert len(demos) == 50
            heldout = set(np.random.default_rng(20261116 + ord(key)).choice(len(demos), 5, replace=False).tolist())
            n = sum(len(group[d]["actions"]) for d in demos)
            shapes = {"image": (n, 128, 128, 3), "image2": (n, 128, 128, 3),
                      "state": (n, 8), "action": (n, 7), "episode_end": (n,)}
            arrays = {name: np.lib.format.open_memmap(cache / f"{key}_{name}.npy", mode="w+",
                      dtype=np.uint8 if name.startswith("image") else np.int64 if name == "episode_end" else np.float32,
                      shape=shape) for name, shape in shapes.items()}
            item = {**task, "key": key, "raw_file": str(path.resolve()), "sha256": sha,
                    "frames": n, "episodes": [], "source_env_kwargs": env,
                    "source_problem_info": json.loads(group.attrs["problem_info"])}
            offset = 0
            for number, name in enumerate(demos):
                demo = group[name]
                action = np.asarray(demo["actions"], dtype=np.float32)
                state = np.concatenate([demo["obs/ee_states"][:], demo["obs/gripper_states"][:]], axis=1).astype(np.float32)
                assert np.isfinite(action).all() and np.isfinite(state).all()
                assert action.shape == (len(state), 7) and state.shape[1] == 8
                assert np.max(np.abs(action)) <= 1.0001
                stop = offset + len(action)
                arrays["action"][offset:stop] = action
                arrays["state"][offset:stop] = state
                arrays["episode_end"][offset:stop] = stop
                arrays["image"][offset:stop] = demo["obs/agentview_rgb"][:][:, ::-1, ::-1, :]
                arrays["image2"][offset:stop] = demo["obs/eye_in_hand_rgb"][:][:, ::-1, ::-1, :]
                split = "validation" if number in heldout else "train"
                item["episodes"].append({"demo": name, "start": offset, "end": stop, "split": split})
                if split == "train":
                    all_train_states.append(state)
                    all_train_actions.append(action)
                if number in (0, 24, 49):
                    video = f"{key}_{name}.mp4"
                    frames = np.concatenate([arrays["image"][offset:stop], arrays["image2"][offset:stop]], axis=2)
                    imageio.mimsave(preview / video, frames, fps=20)
                    html.append(f'<h2>{key}: {task["language"]} / {name}</h2><video controls width="768" src="{video}"></video>')
                offset = stop
            for array in arrays.values():
                array.flush()
            item["train_episodes"] = 45
            item["validation_episodes"] = 5
            manifest["tasks"].append(item)
            print(key, "validated", n, "frames", flush=True)
    stats = {}
    for name, values in (("observation.state", all_train_states), ("action", all_train_actions)):
        a = np.concatenate(values).astype(np.float64)
        stats[name] = {"mean": a.mean(0).tolist(), "std": np.maximum(a.std(0), 1e-6).tolist(),
                       "min": a.min(0).tolist(), "max": a.max(0).tolist()}
    manifest["train_only_stats"] = stats
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (preview / "index.html").write_text("".join(html))
    print("PREPARED", ROOT, flush=True)


if __name__ == "__main__":
    main()
