"""Native policy loading and nonblocking, synchronous-chunk simulation controls."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

PROMPTS = (
    "Pick up the 5 blocks in sequence (red, yellow, wood, green, blue), then place each block separately into its designated target position.",
    "Pick up the 5 blocks in sequence (red, yellow, wood, green, blue), then hover over the target area and stack each block on top of the previous block.",
)


def model_path(value):
    """Two pinned local presets or an explicit checkpoint directory; never download."""
    from lerobot.grad_project.simulation.scene import resolve

    if str(value) == "575":
        path = resolve(
            "outputs/train/smolvla_multitask_5blocks_v3_575ep_fullft_b16_300k/checkpoints/285000/pretrained_model"
        )
    elif str(value) == "865":
        from huggingface_hub.constants import HF_HUB_CACHE

        path = (
            Path(HF_HUB_CACHE)
            / "models--eslab1234--smolvla_multitask_5blocks_v3_865ep_trimmed_from575_285k_fullft_lr1e5_150k"
            / "snapshots/eb236b515e2cc0e1e8d479d455aa733ec9eaaca9"
        )
    else:
        path = Path(value).expanduser().resolve()
    for name in ("model.safetensors", "config.json"):
        if not (path / name).is_file():
            raise FileNotFoundError(path / name)
    return path


class NativePredictor:
    """Same native preprocessing/noise/unnormalization as the saved-video runner."""

    def __init__(self, plan, seed=1030):
        import torch

        from lerobot.grad_project.training.goal_contrast_train import load_policy
        from lerobot.grad_project.training.position_loss import ActionUnnormalize

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; launch in a GPU-enabled desktop terminal")
        self.torch = torch
        self.policy, self.pre, _ = load_policy(plan)
        self.policy.eval().requires_grad_(False)
        self.unnormalize = ActionUnnormalize(Path(plan["processor"])).cuda()
        self.seed = seed
        self.reset()

    def reset(self):
        self.generator = self.torch.Generator().manual_seed(self.seed)
        self.calls = []

    def __call__(self, observation):
        torch = self.torch
        batch = {
            "task": [observation["task"]],
            "observation.state": torch.from_numpy(observation["observation.state"]).unsqueeze(0).cuda(),
        }
        hashes = {}
        for key in ("observation.images.top", "observation.images.wrist"):
            image = observation[key]
            hashes[key] = hashlib.sha256(image.tobytes()).hexdigest()
            batch[key] = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).cuda().float() / 255
        batch = self.pre(batch)
        noise = torch.randn(1, 50, 32, generator=self.generator).cuda()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            normalized = self.policy.predict_action_chunk(batch, noise=noise)
            physical = self.unnormalize(normalized).float().cpu().numpy()[0]
        self.calls.append(
            {
                "call": len(self.calls),
                "state": observation["observation.state"].tolist(),
                "image_hashes": hashes,
            }
        )
        return physical


class PolicyWorker:
    """One GPU thread; never access MuJoCo/GL from this thread."""

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sim-policy")
        self.loading = None
        self.predictor = None

    def load(self, model, processor=None):
        parent = model_path(model)
        processor = parent if processor is None else Path(processor).expanduser().resolve()
        plan = {"parent": str(parent), "processor": str(processor)}
        self.loading = self.executor.submit(self._load, plan)
        return plan

    def _load(self, plan):
        # Release the previous GPU model before allocating another one.
        self.predictor = None
        self.predictor = NativePredictor(plan)

    def request(self, observation, restart=False):
        return self.executor.submit(self._predict, observation, restart)

    def _predict(self, observation, restart):
        if restart:
            self.predictor.reset()
        return self.predictor(observation)

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.predictor = None


class LiveRollout:
    """Pause physics during inference; discard pre-reset/task-change predictions."""

    def __init__(self, env, worker, task=2, refresh=35, seconds=300):
        if task not in (1, 2) or not 1 <= refresh <= 50 or not 0 < seconds <= 300:
            raise ValueError("Task1/2; refresh1..50; duration0..300seconds")
        self.env, self.worker = env, worker
        self.task, self.refresh, self.limit = task, refresh, round(seconds * 30)
        self.playing = False
        self.generation = 0
        self.pending = None
        self.chunk = None
        self.steps = 0
        self.status = "Paused | Space: start"

    def invalidate(self):
        self.generation += 1
        self.chunk = None
        if self.pending is not None:
            self.pending[1].cancel()

    def reset(self, task=None):
        self.playing = False
        if task is not None:
            if task not in (1, 2):
                raise ValueError("Task must be1or2")
            self.task = task
        self.invalidate()
        self.steps = 0
        self.env.reset()
        self.status = "Reset | Space: start"

    def tick(self):
        if not self.playing:
            return
        if self.steps >= self.limit:
            self.playing = False
            self.status = "Time limit reached | R: reset"
            return
        try:
            if self.worker.loading is None:
                self.status = "F5: load575 | F6: load865"
                return
            if not self.worker.loading.done():
                self.status = "Loading model; physics paused"
                return
            self.worker.loading.result()
            if self.pending is not None:
                generation, future = self.pending
                if not future.done():
                    self.status = "Predicting; physics paused"
                    return
                self.pending = None
                if generation == self.generation:
                    chunk = np.asarray(future.result(), dtype=np.float64)
                    if chunk.shape != (50, 6) or not np.isfinite(chunk).all():
                        raise ValueError("Expected50finite six-dimensional commands")
                    self.chunk = chunk
                    self.chunk_step = 0
            if self.chunk is None:
                observation = self.env.observation(PROMPTS[self.task - 1])
                self.pending = (
                    self.generation,
                    self.worker.request(observation, restart=self.steps == 0),
                )
                self.status = "Predicting; physics paused"
                return
            self.env.step(self.chunk[self.chunk_step])
            self.steps += 1
            self.chunk_step += 1
            if self.chunk_step == self.refresh:
                self.chunk = None
            self.status = "Running | Space: pause"
        except Exception as exc:
            self.playing = False
            self.invalidate()
            self.status = f"ERROR: {exc}"
            print(self.status, flush=True)
