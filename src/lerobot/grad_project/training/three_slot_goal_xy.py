"""Training-only readout of the three-slot region center from external-camera tokens."""
import csv
import json
from pathlib import Path

import torch
from torch import nn

CAMERA = "observation.images.camera1"
ORIGIN = (-0.10, 0.0)
SCALE_M = 0.10


def episode_targets(root):
    with (root.parent / "train/episodes.csv").open() as stream:
        centers = {}
        for row in csv.DictReader(stream):
            layout = int(row["layout_id"])
            center = tuple(json.loads(row["center"]))
            if centers.setdefault(layout, center) != center:
                raise ValueError(f"Inconsistent region center for layout {layout}")
    index = sorted(json.loads((root / "meta/three_slot_layouts.json").read_text()),
                   key=lambda row: row["episode_index"])
    if [r["episode_index"] for r in index] != list(range(len(index))):
        raise ValueError("Expected contiguous episode indices")
    xy = torch.tensor([centers[r["layout_id"]] for r in index], dtype=torch.float32)
    target = (xy - xy.new_tensor(ORIGIN)) / SCALE_M
    if target.shape != (len(index), 2) or not (target.abs() <= 1.00001).all():
        raise ValueError("Unexpected region center or coordinate frame")
    return target


def goal_head(tokens, width):
    return nn.Sequential(nn.Linear(width, 16), nn.GELU(), nn.Flatten(start_dim=1),
                         nn.Linear(tokens * 16, 2))


def connector_for_external_camera(policy, batch):
    present = [key for key in policy.config.image_features if key in batch]
    if not present or present[0] != CAMERA:
        raise ValueError("Expected the external camera first in prepare_images()")
    return policy.model.vlm_with_expert.get_vlm_model().connector


class ExternalCameraReadout:
    """SmolVLA calls its connector once per camera in prepare_images order."""
    def __init__(self, head):
        self.head = head
        self.prediction = None

    def capture(self, module, args, output):
        if self.prediction is None:
            self.prediction = self.head(output.float())

    def run(self, policy, batch, forward):
        self.prediction = None
        with connector_for_external_camera(policy, batch).register_forward_hook(self.capture):
            result = forward(batch)
        prediction, self.prediction = self.prediction, None
        if prediction is None:
            raise RuntimeError("No external-camera tokens reached the coordinate head")
        return result, prediction


def initialize(policy, root):
    labels = episode_targets(root)
    device = next(policy.parameters()).device
    # Probe the exact image resizing and connector output shape. Isolate the head's RNG.
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []), torch.no_grad():
        feature = policy.config.image_features[CAMERA]
        image = torch.zeros((1, *feature.shape), device=device)
        images, _ = policy.prepare_images({CAMERA: image})
        tokens = policy.model.vlm_with_expert.embed_image(images[0])
        shape = tuple(tokens.shape[1:])
        head = goal_head(*shape).to(device)
    return ExternalCameraReadout(head), labels, shape


def load_readout(checkpoint, device):
    path = Path(checkpoint) / "goal_xy.pt"
    if not path.exists():
        return None
    saved = torch.load(path, weights_only=True, map_location="cpu")
    with torch.random.fork_rng(devices=[]):
        head = goal_head(*saved["shape"])
    head.load_state_dict(saved["weights"])
    return ExternalCameraReadout(head.to(device).eval())
