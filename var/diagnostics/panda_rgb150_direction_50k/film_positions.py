"""Track unoccluded colored faces in the exact gallery recordings for visual cross-checks."""
import csv
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

out = Path(__file__).resolve().parent
media = out.parents[2] / "var/sites/panda-rgb-rollout-10k/dist/50k/media"
cv2.setNumThreads(1)
def track(movie):
    with subprocess.Popen(["ffmpeg","-loglevel","error","-threads","1","-i",str(movie),"-an",
                           "-vf","fps=4,crop=512:512:0:0","-filter_threads","1","-f","rawvideo",
                           "-pix_fmt","bgr24","pipe:1"],stdout=subprocess.PIPE) as proc:
        size = 512*512*3
        rows = []
        i = 0
        while raw := proc.stdout.read(size):
            h,s,v = cv2.split(cv2.cvtColor(np.frombuffer(raw,np.uint8).reshape(512,512,3),cv2.COLOR_BGR2HSV))
            for c,mask in enumerate(((h<8)|(h>173),(h>=14)&(h<=38),(h>=40)&(h<=95))):
                threshold = (mask & (s>130) & (v>(65 if c != 1 else 140))).astype('uint8')
                _,_,stats,centers=cv2.connectedComponentsWithStats(threshold)
                if len(stats)<=1:
                    continue
                k=1+stats[1:,4].argmax()
                x,y,w,b,a=stats[k]
                if a<100 or w>70 or b>70:
                    continue
                rows.append((movie.stem, i/4, c, round(centers[k][0],1), round(centers[k][1],1), w,b,a))
            i+=1
        if proc.wait()!=0:
            raise RuntimeError(movie)
    return rows

with (out/"film_faces.csv").open("w") as f, ThreadPoolExecutor(4) as pool:
    writer=csv.writer(f)
    writer.writerow(("film","seconds","color_index","u","v","width","height","visible_px"))
    for rows in pool.map(track,sorted(media.glob("*.mp4"))):
        writer.writerows(rows)
