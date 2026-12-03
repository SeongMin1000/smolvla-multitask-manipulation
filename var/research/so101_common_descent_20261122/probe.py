"""Paired original SO101 Task1 commands from the last downward crossing of 20 mm."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import torch

root = Path.cwd()
out = Path(__file__).resolve().parent
old = out.parent / "575_task1_center_bias_100ep_20261117"
sys.path.insert(0, str(root / "project/scripts/tools"))
from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_gradient_conflict import prepare_torch_batch
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

manifest = json.loads((old / "manifest.json").read_text())
source = Path(manifest["data_root"])
single = next((Path.home()/".cache/huggingface/hub/models--eslab1234--smolvla_task1_5blocks_v3_330ep_fullft_b16_150k_v1/snapshots").glob("*/model.safetensors")).parent
checkpoints = {"single": single, "joint": Path(manifest["checkpoint"])}
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(4)
models = {}
for label, path in checkpoints.items():
    model = load_policy_preserving_checkpoint_dtype(path, "cuda").float().eval()
    models[label] = (model, *make_pre_post_processors(model.config, pretrained_path=str(path)))
raw = ds.dataset(source/"data", format="parquet").to_table(
    columns=["episode_index", "frame_index", "index", "task_index", "observation.state", "action"],
    filter=ds.field("episode_index") < 353).to_pandas()
episodes = {}
for ep, g in raw.groupby("episode_index"):
    g = g.sort_values("frame_index")
    assert (g.task_index == 0).all() and np.array_equal(g.frame_index, np.arange(len(g)))
    episodes[ep] = (g["index"].to_numpy(), np.stack(g["observation.state"]), np.stack(g.action))
assert set(episodes) == set(range(353))
del raw
cycles = pd.read_csv(out.parent/"575_demo_placement_audit_20261122/all_cycles.csv").query("task == 1").copy()
assert len(cycles) == 353*5 and not cycles.duplicated(["episode","color"]).any()
refs = pd.read_csv(old/"target_references.csv").query("offset == 0 and task == 'Task2'").set_index("color")[["x_m","y_m","z_m"]]
normal = np.array(manifest["geometry"]["table_plane_normal"])
plane = np.eye(3) - np.outer(normal, normal)
fk = URDFFK(manifest["geometry"]["urdf"])
fk.validate()
colors = ["Red", "Yellow", "Wood", "Green", "Blue"]
records, inputs = [], []
for r in cycles.dropna(subset=["down20"]).itertuples():
    f, release = int(r.down20), int(r.release)
    idx, states, actions = episodes[r.episode]
    h = min(release-f, 50)  # score up to and excluding the first release command
    assert h >= 5
    demo = fk.points(actions[f:f+h])
    ref = fk.points(actions[release:release+1])[0]
    axis = (refs.loc[r.color].to_numpy() - ref) @ plane
    dist = np.linalg.norm(axis)
    assert dist > .005
    seed = r.episode*10000+colors.index(r.color)*100+2
    row = dict(episode=r.episode, color=r.color, frame=f, release=release, horizon=h, seed=seed,
               slot_to_center_mm=dist*1000)
    row.update({f"joint_{j}_deg":states[f,j] for j in range(5)})
    records.append(row)
    inputs.append((idx[f], demo, axis/dist, ref, refs.loc[r.color].to_numpy()))
meta = pd.DataFrame(records)
joints = [f"joint_{j}_deg" for j in range(5)]
for color, g in meta.groupby("color"):
    a = g[joints].to_numpy(dtype=float)
    delta = (a[:,None] - a[None,:] + 180) % 360 - 180
    dist = np.sqrt(np.mean(delta**2,axis=-1))
    np.fill_diagonal(dist, np.inf)
    knn = np.partition(dist,9,axis=1)[:,9]  # ten OTHER episodes, same color
    meta.loc[g.index,"neighbor10_deg"] = knn
    meta.loc[g.index,"typical"] = knn <= np.median(knn)
meta.to_csv(out/"pose_catalog.csv", index=False)
dataset = LeRobotDataset("eslab1234/"+source.name, root=source, return_uint8=True, video_backend="pyav")
start = time.monotonic()
rows = []
for begin in range(0,len(inputs),8):
    group = meta.iloc[begin:begin+8]
    samples = [dataset[int(inputs[i][0])] for i in group.index]
    for s,r in zip(samples,group.itertuples(),strict=True):
        assert (int(s["episode_index"]),int(s["frame_index"]),int(s["task_index"])) == (r.episode,r.frame,0)
    noise = torch.stack([torch.randn(50,32,generator=torch.Generator().manual_seed(int(seed))) for seed in group.seed]).cuda()
    results = {}
    for key,(model,pre,post) in models.items():
        model.reset()
        batch=prepare_torch_batch(samples,pre,torch.device("cuda"))
        batch.pop("action",None)
        with torch.inference_mode():
            results[key]=post(model.predict_action_chunk(batch,noise=noise.clone())).cpu().numpy()
        assert results[key].shape==(len(group),50,6) and np.isfinite(results[key]).all()
    for j,(i,row) in enumerate(group.iterrows()):
        data = row.to_dict()
        _, demo, axis, slot, center = inputs[i]
        for label,predictions in results.items():
            predicted = fk.points(predictions[j,:len(demo)])
            error = ((predicted - demo) @ axis)*1000
            data[label] = np.mean(error[-5:])
            data[label+"_all"] = np.mean(error)
            data[label+"_h30"] = np.mean(error[:30][-5:])
            end=predicted[-5:].mean(axis=0)
            data[label+"_nearer_center"]=np.linalg.norm((end-center)@plane)<np.linalg.norm((end-slot)@plane)
        rows.append(data)
    if begin%160==0:
        print(f"{len(rows)}/{len(meta)} scenes, {time.monotonic()-start:.0f} seconds",flush=True)
pd.DataFrame(rows).to_csv(out/"paired.csv",index=False)
print("DONE",len(rows),flush=True)
