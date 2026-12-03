"""Replay each dev trajectory and encode the exact two views used by the policy."""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.grad_project.training import train_panda_rgb_pair as train

MEDIA = Path("/home/eslab/lerobot/var/sites/panda-rgb-rollout-10k/dist/media")
LOG = Path(__file__).resolve().parent
SOURCE = json.loads((train.RUN / "dev_010000.json").read_text())
SHARD = int(sys.argv[1])
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.20)
torch.manual_seed(train.SEED)
ds = train.base.LeRobotDataset("local/panda_rgb_shuffled_150",root=train.ROOT,video_backend="pyav",
                               delta_timestamps={"action":[i/20 for i in range(50)]})
policy = train.base.load_hybrid_checkpoint(train.RUN / "checkpoints/010000").eval()
pre,post = train.base.make_smolvla_pre_post_processors(policy.config,ds.meta.stats)
view = train.view
for source in SOURCE:
    seed, task = source["seed"], source["task"]
    if (seed-120)%2 != SHARD:
        continue
    tag = f"{seed}-{task}"
    log = LOG / (tag + ".json")
    mp4 = MEDIA / (tag+".mp4")
    if mp4.is_file() and log.is_file():
        continue
    tmp = LOG/(tag+".partial.mp4")
    dims = train.IMAGE_SIZE
    args = ["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
            "-s",f"{2*dims}x{dims}","-framerate","2","-i","pipe:0","-an","-c:v","libx264",
            "-threads","1","-preset","veryfast","-crf","23","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    enc = subprocess.Popen(args,stdin=subprocess.PIPE)
    frames = []
    def recorded_view(env):
        im = view(env)
        enc.stdin.write(np.concatenate(im,axis=1).tobytes())
        frames.append(1)
        return im
    train.view = recorded_view
    start = time.monotonic()
    print("recording",tag,flush=True)
    try:
        row = train.rollout(policy,pre,post,seed,task)
        enc.stdin.close()
        assert enc.wait()==0
        assert len(frames)==(row["steps"]+9)//10
        tmp.replace(mp4)
        log.write_text(json.dumps(row,indent=2))
        print(tag,len(frames),round(time.monotonic()-start,1),row==source,row,flush=True)
    finally:
        train.view = view
        if enc.poll() is None:
            enc.kill()
            enc.wait()
