"""Compare prompts at native observations; use common flow-noise draws for all scenes."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from frames import OUT, MANIFEST, ROOT
sys.path.insert(0,str(Path.cwd()/"project/scripts/tools"))
from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_gradient_conflict import prepare_torch_batch
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors


def main():
    scenes=pd.read_csv(OUT/"scenes.csv")
    data=LeRobotDataset("eslab1234/"+ROOT.name,root=ROOT,return_uint8=True,video_backend="pyav")
    tasks=pd.read_parquet(ROOT/"meta/tasks.parquet").sort_values("task_index").index.tolist()
    assert len(tasks)==2 and "stack" in tasks[1]
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=load_policy_preserving_checkpoint_dtype(Path(MANIFEST["checkpoint"]),"cuda").float().eval()
    pre,post=make_pre_post_processors(model.config,pretrained_path=MANIFEST["checkpoint"])
    references=pd.read_csv(OUT.parent/"575_task1_center_bias_100ep_20261117/target_references.csv").query("offset==0")
    fk=URDFFK(MANIFEST["geometry"]["urdf"])
    normal=np.array(MANIFEST["geometry"]["table_plane_normal"])
    axes={}
    for color,d in references.groupby("color"):
        g=d.set_index("task")[["x_m","y_m","z_m"]]
        ax=(g.loc["Task2"]-g.loc["Task1"]).to_numpy()@(np.eye(3)-np.outer(normal,normal))
        axes[color]=ax/np.linalg.norm(ax)
    seeds=(271127,271128,271129)
    noises=[torch.randn(50,32,generator=torch.Generator().manual_seed(s)).cuda() for s in seeds]
    dest=OUT/"prompt_responses.csv"
    done=set(pd.read_csv(dest)["index"]) if dest.exists() else set()
    pending=scenes[~scenes["index"].isin(done)]
    with dest.open("a") as f:
        writer=csv.writer(f)
        if f.tell()==0: writer.writerow(["ep","color","index","frame","seed0_mm","seed1_mm","seed2_mm","response_mm"])
        for start in range(0,len(pending),4):
            group=list(pending.iloc[start:start+4].itertuples(index=False))
            samples=[]
            for r in group:
                sample=data[r.index]
                assert sample["task"]==tasks[0] and int(sample["episode_index"])==r.ep and int(sample["frame_index"])==r.frame
                samples.extend(dict(sample,task=t) for t in tasks)
            batch=prepare_torch_batch(samples,pre,torch.device("cuda"))
            batch.pop("action",None)
            changes=[]
            with torch.inference_mode():
                for noise in noises:
                    model.reset()
                    cmds=post(model.predict_action_chunk(batch,noise=noise[None].repeat(len(samples),1,1))).cpu().numpy()
                    xyz=fk.points(cmds[:,25:30]).mean(axis=1)*1000
                    changes.append([float((xyz[2*i+1]-xyz[2*i])@axes[r.color]) for i,r in enumerate(group)])
            for r,values in zip(group,np.array(changes).T,strict=True):
                writer.writerow([r.ep,r.color,r.index,r.frame,*values,values.mean()])
            f.flush()
            if start%200==0: print("progress",len(done)+start+len(group),len(scenes),flush=True)
    final=pd.read_csv(dest)
    assert len(final)==len(scenes) and final["index"].is_unique


if __name__=="__main__":
    main()
