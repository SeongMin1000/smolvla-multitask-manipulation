"""Immutable native LIBERO demonstration cache for the selected two-task study."""

import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path("var/libero90_pair")
BASE_REVISION = "d9f33c94a60fb382c90dea2164c96845bd955e28"


def load_manifest():
    return json.loads((ROOT / "manifest.json").read_text())


class PairData:
    def __init__(self):
        self.manifest = load_manifest()
        self.arrays = {}
        self.indices = {}
        for task in self.manifest["tasks"]:
            key = task["key"]
            self.arrays[key] = {name: np.load(ROOT / "cache" / f"{key}_{name}.npy", mmap_mode="r")
                                for name in ("image", "image2", "state", "action", "episode_end")}
            for split in ("train", "validation"):
                self.indices[key, split] = np.concatenate([
                    np.arange(e["start"], e["end"]) for e in task["episodes"] if e["split"] == split
                ])

    def sample(self, key, index, chunk=50):
        a = self.arrays[key]
        end = int(a["episode_end"][index])
        query = np.arange(index, index + chunk)
        task = next(t for t in self.manifest["tasks"] if t["key"] == key)
        return {
            "observation.images.image": torch.from_numpy(np.array(a["image"][index])).permute(2, 0, 1).float() / 255,
            "observation.images.image2": torch.from_numpy(np.array(a["image2"][index])).permute(2, 0, 1).float() / 255,
            "observation.state": torch.from_numpy(np.array(a["state"][index])),
            "action": torch.from_numpy(np.array(a["action"][np.minimum(query, end - 1)])),
            "action_is_pad": torch.from_numpy(query >= end),
            "task": task["language"],
        }

    def batch(self, mode, rng, batch_size=16):
        from torch.utils.data import default_collate
        keys = [mode] * batch_size if mode in ("A", "B") else ["A", "B"] * (batch_size // 2)
        assert len(keys) == batch_size
        return default_collate([self.sample(k, int(rng.choice(self.indices[k, "train"]))) for k in keys])

    def stats(self):
        return {name: {stat: torch.tensor(value) for stat, value in values.items()}
                for name, values in self.manifest["train_only_stats"].items()}


def configure_base():
    from huggingface_hub import snapshot_download
    from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
    base = snapshot_download("lerobot/smolvla_base", revision=BASE_REVISION, local_files_only=True)
    config = PreTrainedConfig.from_pretrained(base)
    config.input_features = {
        "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 128, 128)),
        "observation.images.image2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 128, 128)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
    }
    config.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    config.device = "cuda"
    config.freeze_vision_encoder = False
    config.train_expert_only = False
    config.train_state_proj = True
    config.chunk_size = 50
    config.n_action_steps = 10
    return base, config
