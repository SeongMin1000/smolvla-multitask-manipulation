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

RUN = Path("/mnt/sda1/lerobot_experiments/panda_rgb150_full_ft_100k_20261201")
TASK = sys.argv[1]
SHARD = int(sys.argv[2])
STEP = int(sys.argv[3]) if len(sys.argv) > 3 else 100000
assert STEP in (30000, 60000, 100000) and SHARD in (0, 1) and TASK in ("slot", "stack")
checkpoint = f"{STEP:06d}"
if STEP == 100000:
    MEDIA = RUN / "rollout_video_site/media"
    LOG = RUN / "rollout_recording"
else:
    site = Path(__file__).resolve().parents[2] / "sites/panda-rgb-rollout-10k/dist" / f"fullft-{STEP//1000}k"
    MEDIA = site / "media"
    LOG = Path(__file__).resolve().parent / checkpoint
ORIGINALS = RUN / "heldout" / checkpoint
assert json.loads((RUN / "checkpoints" / checkpoint / "hybrid.json").read_text())["full_finetune"]
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.13)
torch.manual_seed(train.SEED)
ds = train.base.LeRobotDataset("local/panda_rgb_shuffled_150", root=train.ROOT, video_backend="pyav",
                               delta_timestamps={"action":[i / 20 for i in range(50)]})
policy = train.base.load_hybrid_checkpoint(RUN / "checkpoints" / checkpoint).eval()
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

first = [155, 126]
seeds = first + [s for s in range(126,156) if s not in first]
for seed in seeds[SHARD::2]:
    tag = f"{seed}-{TASK}"
    log = LOG / (tag + ".json")
    mp4 = MEDIA / (tag + ".mp4")
    if mp4.is_file() and log.is_file():
        continue
    tmp = MEDIA / (tag + ".partial.mp4")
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
        with np.load(ORIGINALS/(tag+".npz")) as data:
            original = json.loads(str(data["meta"]))
            pos, wrist = data["pos"], data["wrist"]
        errors = []
        def compare(env, obs, geo, action):
            i = len(errors)
            if i < len(pos):
                block = np.asarray([geo["positions"][c] for c in train.COLORS])
                errors.append(max(np.linalg.norm(block-pos[i],axis=1).max(), np.linalg.norm(obs["robot0_eef_pos"]-wrist[i])))
        row = train.rollout(policy, pre, post, seed, TASK, observe_step=compare)
        row["max_common_xyz_error_mm"] = float(max(errors)*1000)
        row["same_success"] = row["success"] == original["success"]
        enc.stdin.close()
        assert enc.wait() == 0
        assert rec.frames == row["steps"] and rec.inference_views == (row["steps"]+9)//10
        tmp.replace(mp4)
        log.write_text(json.dumps(row, indent=2))
        print(tag, rec.frames,round(time.monotonic()-start,1),row["same_success"],row,flush=True)
    finally:
        train.view = view
        if hasattr(rec, "env"):
            rec.env.step = rec.real_step
            del rec.env, rec.real_step
        if enc.poll() is None:
            enc.kill()
            enc.wait()
