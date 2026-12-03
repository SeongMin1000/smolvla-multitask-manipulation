"""Independent, image-space check of the same 60 MP4s shown in the local site."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
tracked=defaultdict(list)
with (out/"film_faces.csv").open() as f:
    for row in csv.DictReader(f):
        if int(row["visible_px"])>150:
            tracked[row["film"],int(row["color_index"])].append([float(row[k]) for k in ("seconds","u","v")])

rows=[]
for task in ("slot","stack"):
    for seed in range(126,156):
        tag=f"{seed}-{task}"
        movie=json.loads((out.parent/"panda_rgb150_50k_rollout_recording"/(tag+".json")).read_text())
        for i,c in enumerate(("red","yellow","green")):
            if c not in movie["lifted"]:
                continue
            arr=np.array(tracked[tag,i])
            # Fixed 512px camera. Images of supported upper tiers lie higher in this view.
            high=arr[:,2]<165
            if not high.any():
                continue
            first_high=arr[high,0][0]
            low=(arr[:,0]>first_high)&(arr[:,2]>(207-(12*i if task=="stack" else 0)))
            if not low.any():
                continue
            sec,u,v=arr[low][0]
            center_u=255.5
            # Projection of 80mm from the board center at the nominal block height.
            # Camera in robosuite's table_arena.xml. Optical depth increases down the board.
            cam_q=np.array([.653,.271,.271,.653]); w,x,y,z=cam_q/np.linalg.norm(cam_q)
            cam_z=np.array([2*(x*z+y*w),2*(y*z-x*w),1-2*(x*x+y*y)])
            block_z=.810+(.020*i if task=="stack" else 0)
            depth=-np.dot(np.array([-.10,0.,block_z])-np.array([.5,0.,1.35]),cam_z)
            pitch=(256/np.tan(np.pi/8))*.080/depth
            actual=int(np.searchsorted([center_u-pitch/2,center_u+pitch/2],u))
            expected=i if task=="slot" else 1
            rows.append(dict(seed=seed,task=task,color=c,seconds=sec,u=u,v=v,region=actual,
                             expected=expected,wrong=actual!=expected,offset_from_target_px=round(u-center_u-(expected-1)*pitch,2)))
with (out/"film_descent.csv").open("w") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys())
    writer.writeheader();writer.writerows(rows)
for task in ("slot","stack"):
    for c in ("red","yellow","green"):
        g=[r for r in rows if r["task"]==task and r["color"]==c]
        print(task,c,len(g),sum(r["wrong"] for r in g),"wrong")
