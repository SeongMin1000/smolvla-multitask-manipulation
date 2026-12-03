"""Cross the first 210 policy steps and the remaining rollout on two extreme cases."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from closed_loop import HERE, RUNS, PROMPTS, HORIZON, REPLAN, RolloutLog, ThreeSlots, layouts, load, observations
from lerobot.grad_project.simulation.collect_custom_goal_pair import state_vector

RUN = {"vanilla": RUNS / "three_slot_off_30000", "moe": RUNS / "three_slot_moe_eq11_30k_20261125/model"}
CUT = 210


@torch.inference_mode()
def rollout(lid, layout, models, prefix, suffix, slot="left", *, prefix_cache=None):
    playback = prefix_cache is not None and "cuda_rng" in prefix_cache
    for policy, _, _ in models.values():
        policy.reset()
    env = ThreeSlots(layout)
    try:
        torch.manual_seed(271828 + lid)
        obs = env.start()
        log = RolloutLog(env,slot)
        first_open = None
        touchdown = None
        for index in range(HORIZON):
            cached_prefix = playback and index < CUT
            if index % REPLAN == 0:
                state, images = state_vector(obs), env.images()
                if index in (0, CUT):
                    digest = hashlib.sha256(state.tobytes() + b"".join(im.tobytes() for im in images)).hexdigest()
                    if index == 0:
                        initial = digest
                    else:
                        physical = hashlib.sha256()
                        for value in (env.sim.get_state().flatten(), env.sim.data.ctrl, env.sim.data.qacc_warmstart,
                                      env.robots[0].controller.goal_pos, env.robots[0].controller.goal_ori):
                            physical.update(np.asarray(value).tobytes())
                        at_cut = dict(digest=digest, physics=physical.hexdigest(), xyz=env.position().tolist(),
                                      holding=bool(env._check_grasp(env.robots[0].gripper,env.block)),
                                      dz_mm=float(1000*(env.position()[2]-env.board-env.half[2])),
                                      hover_center_xy_mm=((env.position()[:2]-env.center)*1000).tolist(),
                                      hand_to_block_mm=((obs["robot0_eef_pos"]-env.position())*1000).tolist())
                if index == CUT and prefix_cache is not None:
                    if playback:
                        torch.cuda.set_rng_state(prefix_cache["cuda_rng"])
                        torch.set_rng_state(prefix_cache["cpu_rng"])
                    else:
                        prefix_cache["cuda_rng"] = torch.cuda.get_rng_state()
                        prefix_cache["cpu_rng"] = torch.get_rng_state()
                if not cached_prefix:
                    policy, pre, post = models[prefix if index<CUT else suffix]
                    batch = {"observation.state":torch.from_numpy(state)[None],"task":[PROMPTS[slot]]}
                    for k, image in enumerate(images,1):
                        batch[f"observation.images.camera{k}"] = torch.from_numpy(image).permute(2,0,1)[None].float()/255
                    command = post(policy.predict_action_chunk(pre(batch)))[0].detach().cpu().numpy()
                    assert command.shape==(50,7) and np.isfinite(command).all()
            if cached_prefix:
                action = prefix_cache["actions"][index]
            else:
                action = np.clip(command[index%REPLAN],-1,1)
                if prefix_cache is not None and index < CUT:
                    prefix_cache["actions"].append(action.copy())
            obs, *_ = env.step(action)
            log.update()
            metrics = log.result()
            if log.lifted and first_open is None and action[-1]<0:
                first_open = [index+1,metrics["xy_error_mm"]]
            if log.lifted and touchdown is None and env.check_contact(env.block,"table_collision"):
                touchdown = [index+1,metrics["xy_error_mm"]]
            if metrics["success"]:
                break
        return dict(layout_id=lid, task=slot, prefix=prefix,suffix=suffix, initial=initial, at_cut=at_cut,
                    first_open=first_open,touchdown=touchdown,**{k:metrics[k] for k in (
                        "steps","lifted","placed","success","actual_slot","failure","xy_error_mm","lateral_mm")})
    finally:
        env.close()


def main():
    torch.set_num_threads(1)
    models={key:load(run/"checkpoints/030000") for key,run in RUN.items()}
    original={}
    for key,run in RUN.items():
        with (run/"final_test/episodes.csv").open() as stream:
            original[key]={int(r["layout_id"]):r for r in csv.DictReader(stream) if r["task"]=="left"}
    saved=[]
    for lid, layout in layouts("eval",2,9):
        for prefix in RUN:
            native=rollout(lid,layout,models,prefix,prefix)
            old=original[prefix][lid]
            assert old["initial_sha256"]==native["initial"]
            native["original_xy_mm"]=float(old["xy_error_mm"])
            print("native replay",lid,prefix,native["xy_error_mm"],native["original_xy_mm"],flush=True)
            opposite=next(k for k in RUN if k!=prefix)
            crossed=rollout(lid,layout,models,prefix,opposite)
            assert crossed["at_cut"]==native["at_cut"], (crossed["at_cut"],native["at_cut"])
            saved.extend((native,crossed))
            (HERE/"phase_swap_cases.json").write_text(json.dumps(saved,indent=2)+"\n")
            print("crossed",lid,prefix,opposite,crossed["xy_error_mm"],flush=True)


if __name__=="__main__":
    main()
