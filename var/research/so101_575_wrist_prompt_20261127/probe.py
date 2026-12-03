"""Cross both prompts with both wrist sources in the archived matched SO-101 pairs."""
import json
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / "descent_correction_20261122"
REFERENCE = OUT.parent / "575_task1_center_bias_100ep_20261117"
sys.path.insert(0, str(Path.cwd() / "project/scripts/tools"))
from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_gradient_conflict import prepare_torch_batch
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors


def main():
    meta = json.loads((REFERENCE / "manifest.json").read_text())
    early = Path(meta["data_root"])
    late = Path.home() / ".cache/huggingface/lerobot/eslab1234/smolvla_task1_hil_575_285k_v4_120ep_trimmed_merged"
    datasets = [LeRobotDataset("eslab1234/" + p.name, root=p, return_uint8=True, video_backend="pyav") for p in (early,late)]
    starts = [pd.read_parquet(p/"meta/episodes",columns=["episode_index","dataset_from_index"])
              .set_index("episode_index").dataset_from_index for p in (early,late)]
    frames = [pd.read_csv(SOURCE/f"{name}_release.csv").set_index(["ep","color"]).frame for name in ("real","added")]
    pairs = pd.read_csv(SOURCE/"swaps.csv")
    assert len(pairs)==29 and not pairs.duplicated(["color","old_ep","new_ep"]).any()
    prompts = pd.read_parquet(early/"meta/tasks.parquet").sort_values("task_index").index.tolist()
    assert len(prompts)==2 and "stack" in prompts[1]
    reference = pd.read_csv(REFERENCE/"target_references.csv").query("offset == 0").set_index(["color","task"])
    fk = URDFFK(meta["geometry"]["urdf"])
    normal = np.asarray(meta["geometry"]["table_plane_normal"])
    plane = np.eye(3) - np.outer(normal,normal)
    ck = Path(meta["checkpoint"])
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_policy_preserving_checkpoint_dtype(ck,"cuda").float().eval()
    pre,post = make_pre_post_processors(model.config,pretrained_path=str(ck))
    rows = []
    for i,p in enumerate(pairs.itertuples()):
        images = []
        for ds,first,fr,ep in zip(datasets,starts,frames,(p.old_ep,p.new_ep),strict=True):
            frame = int(fr.loc[(ep,p.color)])
            s = ds[int(first.loc[ep])+frame]
            assert int(s["frame_index"])==frame and int(s["episode_index"])==ep and s["task"]==prompts[0]
            images.append(s)
        ref_xy = reference.loc[p.color,["x_m","y_m","z_m"]]
        axis = (ref_xy.loc["Task2"].to_numpy()-ref_xy.loc["Task1"].to_numpy()) @ plane
        axis /= np.linalg.norm(axis)
        wrist_key = "observation.images.wrist"
        conditions = list(product(range(2),repeat=3))  # top+state source, wrist source, instruction
        samples = [dict(images[top], **{wrist_key: images[wrist][wrist_key], "task":prompts[task]})
                   for top,wrist,task in conditions]
        color_index=["Red","Yellow","Wood","Green","Blue"].index(p.color)
        archive_seed=221122+100*color_index+int((pairs.color.iloc[:i+1]==p.color).sum())
        for draw in range(3):
            seed=archive_seed if draw==0 else 271127 + i*10 + draw
            noise = torch.randn(1,50,32,generator=torch.Generator().manual_seed(seed))
            for j in (0,4):
                batch = prepare_torch_batch(samples[j:j+4],pre,torch.device("cuda"))
                batch.pop("action",None)
                model.reset()
                with torch.inference_mode():
                    preds = post(model.predict_action_chunk(batch,noise=noise.repeat(4,1,1).cuda())).cpu().numpy()
                for (top,wrist,task),cmd in zip(conditions[j:j+4],preds,strict=True):
                    inward = (fk.points(cmd[25:30]).mean(axis=0) - ref_xy.loc["Task1"].to_numpy()) @ axis * 1000
                    rows.append(dict(old_ep=p.old_ep,new_ep=p.new_ep,color=p.color,draw=draw,seed=seed,
                                     top_state=top,wrist=wrist,task=task,inward_mm=float(inward)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"outputs.csv",index=False)
    scores=df.pivot(index=["old_ep","new_ep","color","draw","top_state","wrist"],columns="task",values="inward_mm")
    gap=(scores[1]-scores[0]).rename("stack_minus_slot_mm")
    paired = gap.groupby(["old_ep","new_ep","color","top_state","wrist"]).mean().unstack(["top_state","wrist"])
    paired.columns=["early_both","early_top_late_wrist","late_top_early_wrist","late_both"]
    paired["late_wrist_effect_early_top"]=paired.early_top_late_wrist-paired.early_both
    paired["late_wrist_effect_late_top"]=paired.late_both-paired.late_top_early_wrist
    paired["mean_wrist_effect"]=(paired.late_wrist_effect_early_top+paired.late_wrist_effect_late_top)/2
    paired.to_csv(OUT/"pairs.csv")
    print("Pairs:",len(paired),"means:",paired.mean().round(2).to_dict(),flush=True)
    print("Negative wrist effect in",(paired.mean_wrist_effect<0).sum(),"pairs")
    print(paired.groupby(level="color").mean().round(2).to_string())


if __name__=="__main__":
    main()
