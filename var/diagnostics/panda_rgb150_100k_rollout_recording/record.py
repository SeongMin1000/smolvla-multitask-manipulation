"""Record both simulated cameras before each 20 Hz environment action."""
import json
import subprocess
import sys
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from lerobot.grad_project.training import train_panda_rgb_pair as train

MEDIA = Path("/home/eslab/lerobot/var/sites/panda-rgb-rollout-10k/dist/100k/media")
LOG = Path(__file__).resolve().parent
ORIGINALS = Path("/home/eslab/lerobot/var/diagnostics/panda_rgb150_direction_100k/rollouts.json")
METRICS = ("seed", "task", "steps", "lifted", "placed_order", "final_at_goal", "success")
raw = json.loads(ORIGINALS.read_text())
assert all(row["checkpoint"] == 100_000 for row in raw)
assert {(row["seed"], row["task"]) for row in raw} == {(s,t) for s in range(126,156) for t in ("slot","stack")}
SOURCE = [{k: row[k] for k in METRICS} for row in raw]
TASK = sys.argv[1]
SHARD = int(sys.argv[2])
assert SHARD in (0,1)
torch.set_num_threads(1)
torch.cuda.set_per_process_memory_fraction(.13)
torch.manual_seed(train.SEED)
ds = train.base.LeRobotDataset("local/panda_rgb_shuffled_150", root=train.ROOT, video_backend="pyav",
                               delta_timestamps={"action":[i / 20 for i in range(50)]})
policy = train.base.load_hybrid_checkpoint(train.RUN / "checkpoints/100000").eval()
pre, post = train.base.make_smolvla_pre_post_processors(policy.config, ds.meta.stats)
view = train.view

class Recorder:
    def __init__(self, encoder, poster):
        self.encoder = encoder
        self.poster = poster
        self.frames = 0
        self.inference_views = 0
        self.decision_images = None

    def decision_view(self, env):
        if self.frames == 0:
            self.real_step = env.step
            env.step = self.observed_step
            self.env = env
        assert self.frames % 10 == 0
        assert self.decision_images is None
        self.inference_views += 1
        self.decision_images = view(env)
        return self.decision_images

    def observed_step(self, action):
        if self.frames % 10 == 0:
            assert self.decision_images is not None
            images = self.decision_images
            self.decision_images = None
        else:
            images = view(self.env)
        frame = np.concatenate(images, axis=1)
        if self.frames == 0:
            Image.fromarray(frame).save(self.poster, quality=90)
        self.encoder.stdin.write(frame.tobytes())
        self.frames += 1
        return self.real_step(action)

first = [152, 130, 127, 148]
seeds = first + [s for s in range(126,156) if s not in first]
for seed in seeds[SHARD::2]:
    original, = [r for r in SOURCE if r["seed"] == seed and r["task"] == TASK]
    tag = f"{seed}-{TASK}"
    log = LOG / (tag + ".json")
    mp4 = MEDIA / (tag + ".mp4")
    if mp4.is_file() and log.is_file():
        continue
    tmp = LOG / (tag + ".partial.mp4")
    dims = train.IMAGE_SIZE
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{2*dims}x{dims}", "-framerate", "20", "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "2",
            "-preset", "veryfast", "-crf", "25", "-g", "40", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    enc = subprocess.Popen(args, stdin=subprocess.PIPE)
    rec = Recorder(enc, MEDIA / (tag + ".jpg"))
    train.view = rec.decision_view
    start = time.monotonic()
    print("recording", tag, flush=True)
    try:
        random.seed(train.SEED + seed)
        np.random.seed(train.SEED + seed)
        row = train.rollout(policy, pre, post, seed, TASK)
        enc.stdin.close()
        assert enc.wait() == 0
        assert rec.frames == row["steps"] and rec.inference_views == (row["steps"]+9)//10
        tmp.replace(mp4)
        log.write_text(json.dumps(row, indent=2))
        print(tag, rec.frames,round(time.monotonic()-start,1),row==original,row,flush=True)
    finally:
        train.view = view
        if hasattr(rec, "env"):
            rec.env.step = rec.real_step
            del rec.env, rec.real_step
        if enc.poll() is None:
            enc.kill()
            enc.wait()
