"""Compare post-grasp refresh intervals, plus paired image-only shifts of the goal outline."""
import csv
import hashlib
import sys
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from lerobot.grad_project.simulation import three_slot_experiment as exp
from lerobot.grad_project.training import three_slot_goal_xy as xy
from lerobot.grad_project.training.train_three_slot_off import load_hybrid_checkpoint
from lerobot.policies.factory import make_pre_post_processors

OUT = Path(__file__).resolve().parent
RUN = Path("var/custom_goal_pair/three_slot_25layouts_75ep_20261123/goal_xy_experiment/model")
CK = RUN / "checkpoints/030000"
BRANCH = 160  # Both arms have lifted; still before either trajectory peaks.
SLOT = "center"
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(0.15)

def predict(state, imgs):
    batch = {"observation.state":torch.from_numpy(state)[None], "task":[exp.PROMPTS[SLOT]]}
    for k,img in enumerate(imgs, 1):
        batch[f"observation.images.camera{k}"] = torch.from_numpy(img).permute(2,0,1)[None].float()/255
    with torch.inference_mode():
        pred, center = readout.run(policy, pre(batch), policy.predict_action_chunk)
        return post(pred)[0].detach().cpu().numpy(), (center[0].cpu().numpy()*xy.SCALE_M + xy.ORIGIN) * 1000

def shifted_images(env, ghost, state, step, layout_id):
    # A separate renderer changes only the six non-colliding goal markings. All three predictions see
    # the same physics pose, state, prompt and flow noise. The live trajectory is never modified.
    ghost.sim.set_state(env.sim.get_state())
    site_ids=[ghost.sim.model.site_name2id(f"border_{a}_{j}") for a,n in ((0,2),(1,4)) for j in range(n)]
    original=ghost.sim.model.site_pos[site_ids].copy()
    variants={}
    try:
        for shift in (0, -15, 15):
            positions=original.copy()
            positions[:,1]+=shift/1000
            ghost.sim.model.site_pos[site_ids]=positions
            ghost.sim.forward()
            imgs=ghost.images()
            with torch.random.fork_rng(devices=[0]):
                actions, center=predict(state,imgs)
            variants[shift]=(imgs, actions, center)
        for shift,(imgs,act,p) in variants.items():
            pixels=[np.any(im!=ref,axis=2).sum() for im,ref in zip(imgs,variants[0][0])]
            if shift: assert sum(pixels)>0
            vision.append(dict(layout=layout_id,step=step,goal_shift_mm=shift,readout_y_mm=float(p[1]),
                action_y_first=float(act[0,1]),action_y_10mean=float(act[:10,1].clip(-1,1).mean()),
                external_pixels_changed=int(pixels[0]),wrist_pixels_changed=int(pixels[1])))
    finally:
        ghost.sim.model.site_pos[site_ids]=original
        ghost.sim.forward()

def digest(env,obs,images):
    return hashlib.sha256(env.sim.get_state().flatten().tobytes()+exp.state_vector(obs).tobytes()+
        b"".join(im.tobytes() for im in images)).hexdigest()

def run(i, layout, interval, common, ghost):
    seed=271828+i
    env=exp.ThreeSlots(layout,512)
    try:
        torch.manual_seed(seed)
        obs=env.start();policy.reset();log=exp.RolloutLog(env,SLOT)
        touchdown=None
        prefix_actions, branch_digest, branch_rng = common
        for step in range(500):
            if step < BRANCH and interval!=10:
                action=prefix_actions[step]
            else:
                if step==BRANCH:
                    images=env.images()
                    d=digest(env,obs,images)
                    if interval==10:
                        branch_digest=d
                        branch_rng=(torch.get_rng_state(),torch.cuda.get_rng_state())
                    else:
                        assert branch_digest==d
                        torch.set_rng_state(branch_rng[0]);torch.cuda.set_rng_state(branch_rng[1])
                cadence=10 if step < BRANCH else interval
                offset = (step if step < BRANCH else step - BRANCH) % cadence
                if cadence > 10 and step % 10 == 0 and offset != 0:
                    # Consume the draw that interval 10 uses here so the next shared
                    # prediction time gets the exact same noise as the baseline.
                    if inspect_tail and 170 <= step <= 290:
                        with torch.random.fork_rng(devices=[0]):
                            fresh, _ = predict(exp.state_vector(obs), env.images())
                        old_actions = chunk[offset:offset+10,1].clip(-1,1)
                        new_actions = fresh[:10,1].clip(-1,1)
                        tails.append(dict(layout=i,step=step,chunk_offset=offset,
                            block_y_mm=float(1000*(env.position()[1]-env.center[1])),
                            old_y_mean=float(old_actions.mean()),fresh_y_mean=float(new_actions.mean())))
                    policy.model.sample_noise((1, policy.config.chunk_size, policy.config.max_action_dim), "cuda")
                if offset == 0:
                    imgs=env.images();st=exp.state_vector(obs)
                    if step==0:
                        char=hashlib.sha256(st.tobytes()+b"".join(im.tobytes() for im in imgs)).hexdigest()
                        assert char==refs[i]['initial_sha256']
                    if ghost is not None and interval==10 and step in (180,210,240,280):
                        shifted_images(env,ghost,st,step,i)
                    # The original 10-step inference uses its original random draws. Additional
                    # refreshes use a per-frame seed without advancing that shared random stream.
                    with torch.random.fork_rng(devices=[0]) if step%10 else nullcontext():
                        if step%10: torch.manual_seed(95_000_000+i*1000+step)
                        chunk,_ = predict(st,imgs)
                action=np.clip(chunk[offset],-1,1)
                if step<BRANCH and interval==10:
                    prefix_actions.append(action.copy())
            obs,*_=env.step(action)
            log.update()
            result=log.result()
            if touchdown is None and log.lifted and env.check_contact(env.block,'table_collision'):
                delta=(env.position()[:2]-env.center)*1000
                touchdown=(step+1,float(np.linalg.norm(delta)),float(delta[1]))
            if result['success']:break
        drift=np.linalg.norm(np.asarray(result['final_xyz'])-json.loads(refs[i]['final_xyz']))*1000
        if interval==10: assert drift<0.2 and result['success']==(refs[i]['success']=='True'), (i,drift)
        row=dict(layout=i,replan=interval,branch_step=BRANCH,branch_hash=branch_digest,
                 touchdown_frame=touchdown[0] if touchdown else None,
                 touchdown_xy_mm=touchdown[1] if touchdown else None,touchdown_y_mm=touchdown[2] if touchdown else None,
                 end_xy_mm=result['xy_error_mm'],end_y_mm=result['lateral_mm'],
                 placed=result['placed'],success=result['success'],failure=result['failure'])
        print(row,flush=True)
        results.append(row)
        return prefix_actions,branch_digest,branch_rng
    finally:
        env.close()

def save(name, values):
    with (OUT/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=values[0].keys())
        writer.writeheader();writer.writerows(values)

with (RUN/'final_test/episodes.csv').open() as stream:
    refs={int(r['layout_id']):r for r in csv.DictReader(stream) if r['task']==SLOT}
policy=load_hybrid_checkpoint(CK).to('cuda').eval()
readout=xy.load_readout(CK,'cuda')
pre,post=make_pre_post_processors(policy.config,pretrained_path=str(CK),preprocessor_overrides={'device_processor':{'device':'cuda'}})
inspect_tail = "--tail" in sys.argv
long_intervals = "--long" in sys.argv or inspect_tail
vision=[];results=[];tails=[]
for i in ((21,) if inspect_tail else (21,19)):
    _,layout=next(exp.layouts('eval',1,i))
    ghost=exp.ThreeSlots(layout,512) if i==21 and not long_intervals else None
    if ghost: ghost.start()
    common=([],None,None)
    try:
        for interval in ((10,50) if inspect_tail else (10,20,50) if long_intervals else (10,5,1)):
            common=run(i,layout,interval,common,ghost)
            if not inspect_tail: save('center_replan_long_19_21.csv' if long_intervals else 'center_replan_19_21.csv',results)
            if tails: save('center_old_fresh_chunk_21.csv',tails)
            if vision: save('center_vision_shift_21.csv',vision)
    finally:
        if ghost:ghost.close()
