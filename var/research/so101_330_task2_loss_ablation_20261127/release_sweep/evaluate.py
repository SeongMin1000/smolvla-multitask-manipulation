"""Paired 0.5 s offline forecasts at a fixed 30 Hz, before demonstrated release."""
from pathlib import Path
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
import json
import sys
import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_model
from torch.utils.data import DataLoader, Subset
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.collate import lerobot_collate_fn

out = Path(__file__).resolve().parent
root = Path.cwd()
sys.path.insert(0, str(root / "project/scripts/train"))
import so101_330_task2_ablation as experiment
from analyze_smolvla_descent_slot_direction import URDFFK
from train_smolvla_575_fullft_pcgrad_pair import prepare

def evaluate():
    experiment.configure()
    models = {}
    for arm in ("OFF","ON"):
        path = experiment.checkpoint(arm,10000) / "pretrained_model"
        config = PreTrainedConfig.from_pretrained(path)
        config.device = "cuda"
        model = SmolVLAPolicy(config).float().eval()
        load_model(model,str(path / "model.safetensors"),strict=True)
        models[arm] = model.cuda()
    pre,post = make_pre_post_processors(config,pretrained_path=str(experiment.BASE))
    ref = experiment.RESEARCH / "575_task1_center_bias_100ep_20261117"
    geometry = json.loads((ref / "manifest.json").read_text())["geometry"]
    fk = URDFFK(geometry["urdf"])
    normal = geometry["table_plane_normal"]
    plane = np.eye(3)-np.outer(normal,normal)
    targets = pd.read_csv(ref/"target_references.csv").query("offset==0 and task=='Task2'").set_index("color")
    for label,path,plan_name in (("HIL",experiment.LATER,"added_release"),("original",experiment.DATA,"real_release")):
        dataset = experiment.dataset(path)
        meta = pd.read_parquet(path/"meta/episodes").set_index("episode_index")
        plan = pd.read_csv(experiment.RESEARCH/"descent_correction_20261122"/(plan_name+".csv"))
        plan = plan[plan.release>=90]
        records = []
        for row in plan.itertuples():
            start = int(meta.at[row.ep,"dataset_from_index"])
            release_action = dataset[start+row.release]["action"][0].numpy()
            axis = (targets.loc[row.color,["x_m","y_m","z_m"]].to_numpy(float)-fk.points(release_action)) @ plane
            axis /= np.linalg.norm(axis)
            for lead in [*range(90,14,-3),29]:
                records.append((row.ep,row.color,row.release,row.seed,lead,start+row.release-lead,axis))
        loader = DataLoader(Subset(dataset,[r[5] for r in records]),batch_size=12,shuffle=False,num_workers=4,
                            prefetch_factor=1,collate_fn=lerobot_collate_fn)
        results = []
        for raw in loader:
            group = records[len(results):len(results)+len(raw["action"])]
            assert all(int(raw["episode_index"][i])==r[0] and int(raw["frame_index"][i])==r[2]-r[4] for i,r in enumerate(group))
            assert not raw["action_is_pad"][:,:16].any()
            origin = fk.points(raw["observation.state"].numpy())
            axes = np.stack([r[6] for r in group])
            def project(points):
                return ((points-origin)*axes).sum(axis=1)*1000
            demo = project(fk.points(raw["action"][:,15].numpy()))
            batch = prepare(raw,pre)
            batch.pop("action")
            noise = torch.stack([torch.randn((50,32),generator=torch.Generator().manual_seed(int(r[3]))) for r in group]).cuda()
            forecasts,checks = {},{}
            for arm,model in models.items():
                model.reset()
                pred = post(model.predict_action_chunk(batch,noise=noise.clone())).cpu().numpy()
                forecasts[arm] = project(fk.points(pred[:,15]))
                checks[arm] = project(fk.points(pred[:,25:30]).mean(1))
            for i,(ep,color,release,seed,lead,index,axis) in enumerate(group):
                results.append(dict(ep=ep,color=color,release=release,lead=lead,demo=demo[i],A=forecasts["OFF"][i],
                                    B=forecasts["ON"][i],old_A=checks["OFF"][i],old_B=checks["ON"][i]))
            if len(results)%480==0:
                print(label,len(results),"/",len(records),flush=True)
        frame = pd.DataFrame(results)
        control = frame[frame.lead==29].set_index(["ep","color"])
        for arm,col in (("OFF","old_A"),("ON","old_B")):
            old = pd.read_csv(out.parent/"evaluation"/(arm+"_010000.csv"))
            old = old[old.source==("later" if label=="HIL" else "original")].set_index(["ep","color"])
            delta = (control[col]-old.loc[control.index,"motion_mm"]).abs().max()
            print(label,arm,"archived control max absolute difference (mm)",delta,flush=True)
            assert delta < .25
        grid = frame[frame.lead!=29].drop(columns=["old_A","old_B"])
        assert len(grid)==len(plan)*26 and not grid.duplicated(["ep","color","lead"]).any()
        grid.to_csv(out/(label+".csv"),index=False)

if __name__=="__main__":
    with torch.inference_mode():
        evaluate()
