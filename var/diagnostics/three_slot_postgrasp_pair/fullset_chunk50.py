"""Evaluate the 30k CoRL checkpoint on its original 75 held-out scenes at two chunk schedules."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from lerobot.grad_project.simulation import three_slot_experiment as exp
from lerobot.grad_project.training import three_slot_goal_xy as goal_xy
from lerobot.grad_project.training.train_three_slot_off import load_hybrid_checkpoint
from lerobot.policies.factory import make_pre_post_processors

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "var/custom_goal_pair/three_slot_25layouts_75ep_20261123/goal_xy_experiment/model"
CHECKPOINT = SOURCE / "checkpoints/030000"
OUT = Path(__file__).resolve().parent / "fullset_chunk50"
SWITCHES = {"full50": 0, "after160": 160}
HORIZON = 500

def read_rows(path):
    if not path.exists():
        return {}
    with path.open() as stream:
        return {(int(r["layout_id"]), r["task"]):r for r in csv.DictReader(stream)}

def save_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    values = list(rows.values())
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=values[0].keys())
        writer.writeheader()
        writer.writerows(values)
    tmp.replace(path)

@torch.inference_mode()
def evaluate(policy, readout, pre, post, i, layout, slot, switch, ref):
    env = exp.ThreeSlots(layout, 512)
    try:
        seed = int(ref["seed"])
        assert seed == 271828+i and ref["prompt"] == exp.PROMPTS[slot]
        assert np.array_equal(json.loads(ref["center"]),layout.center)
        assert np.array_equal(json.loads(ref["spawn"]),layout.spawn)
        torch.manual_seed(seed)
        obs = env.start()
        policy.reset()
        log = exp.RolloutLog(env, slot)
        lifted_before_switch = None
        first_lift = None
        first_placed = None
        first_touch = None
        for step in range(HORIZON):
            if step == switch:
                lifted_before_switch = bool(log.lifted)
            cadence = 10 if step < switch else 50
            index = (step if step < switch else step-switch) % cadence
            if index == 0:
                state,images = exp.state_vector(obs),env.images()
                if step == 0:
                    initial = hashlib.sha256(state.tobytes()+b"".join(im.tobytes() for im in images)).hexdigest()
                    assert initial == ref["initial_sha256"],(i,slot,initial)
                batch = {"observation.state":torch.from_numpy(state)[None], "task":[exp.PROMPTS[slot]]}
                for n,im in enumerate(images,1):
                    batch[f"observation.images.camera{n}"] = torch.from_numpy(im).permute(2,0,1)[None].float()/255
                inputs = pre(batch)
                pred,_ = readout.run(policy, inputs, policy.predict_action_chunk)
                chunk = post(pred)[0].detach().cpu().numpy()
                assert chunk.shape==(50,7) and np.isfinite(chunk).all()
            elif step % 10 == 0:
                # Match the original 10-step run's noise on update frames shared by both runs.
                policy.model.sample_noise((1,policy.config.chunk_size,policy.config.max_action_dim),"cuda")
            obs,*_=env.step(np.clip(chunk[index],-1,1))
            log.update()
            result=log.result()
            if log.lifted and first_lift is None:
                first_lift=step+1
            if log.lifted and first_touch is None and env.check_contact(env.block,"table_collision"):
                first_touch = float(np.linalg.norm(env.position()[:2]-env.targets[exp.SLOTS.index(slot)])*1000)
            if result["placed"] and first_placed is None:
                first_placed=step+1
            if result["success"]:
                break
        return dict(layout_id=i,task=slot,seed=seed,initial_sha256=initial,switch_step=switch,
                    lifted_before_switch=lifted_before_switch,first_lift=first_lift,first_placed=first_placed,
                    touchdown_xy_mm=first_touch,**{k:v for k,v in result.items() if k!="task"})
    finally:
        env.close()

def main():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.15)
    OUT.mkdir(exist_ok=True)
    refs=read_rows(SOURCE/"final_test/episodes.csv")
    assert len(refs)==75
    files={s:OUT/(s+".csv") for s in SWITCHES}
    saved={s:read_rows(p) for s,p in files.items()}
    policy=load_hybrid_checkpoint(CHECKPOINT).to("cuda").eval()
    readout=goal_xy.load_readout(CHECKPOINT,"cuda")
    pre,post=make_pre_post_processors(policy.config,pretrained_path=str(CHECKPOINT),
                                      preprocessor_overrides={"device_processor":{"device":"cuda"}})
    for i,layout in exp.layouts("eval",25,5):
        for slot in exp.SLOTS:
            for arm,switch in SWITCHES.items():
                key=(i,slot)
                if key in saved[arm]:
                    continue
                r=evaluate(policy,readout,pre,post,i,layout,slot,switch,refs[key])
                saved[arm][key]=r
                save_rows(files[arm], saved[arm])
                print(arm,len(saved[arm]),i,slot,r["lifted"],r["placed"],r["success"],
                      round(r["xy_error_mm"],1),flush=True)
    for arm in SWITCHES: assert saved[arm].keys()==refs.keys()

if __name__=="__main__":
    main()
