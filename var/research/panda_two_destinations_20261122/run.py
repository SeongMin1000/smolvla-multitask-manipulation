"""Fork the exact same held-block state toward two placements that an expert verifies."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from lerobot.grad_project.simulation.collect_custom_goal_pair import control
from lerobot.grad_project.simulation.collect_five_block_demos import DemoFailure
from lerobot.grad_project.simulation.panda_smooth_pose_flow import SmoothCollector

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("postgrasp_model", OUT.parent/"panda150k_postgrasp_prompt_20261122/run.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
CONFIG = base.RUN/"train/rollout_150000/config_050.json"
HORIZON = 360
HZ = 20
# First ten held-out stack layouts by episode ID, independent of policy outcomes.
SAMPLE = sorted(e for e,r in base.entries.items() if r["split"]=="validation" and r["task"]=="stack")[:10]

def get_context(ep, color):
    entry = base.entries[ep]
    assert ep in SAMPLE
    with h5py.File(Path(base.META["raw_source"])/entry["source_file"]) as f:
        rec=json.loads(f.attrs["record"])
        anchor=next(e["frame"] for e in rec["events"] if e["event"]=="lift" and e["color"]==color)
        assert f["phase"][anchor]==b"transport" and f["color"][anchor].decode()==color
        return dict(ep=ep, color=color, record=rec, anchor=anchor, replay=f["action"][:anchor],
                    ref_state=f["state"][anchor], ref_physics=f["physics"][anchor],
                    ref_frames=[f["obs/"+c+"_image"][anchor] for c in base.CAMERAS])

def render(env):
    return [env.sim.render(width=512,height=512,camera_name=c)[::-1].copy() for c in base.CAMERAS]

def start(ctx):
    rec=ctx["record"]
    env=base.make_env("stack",rec["seed"],512,True,CONFIG)
    try:
        env.set_episode_plan(rec["episode_plan"])
        obs=env.reset()
        for cam in base.CAMERAS:
            env._observables[cam+"_image"].set_enabled(False)
        for act in ctx["replay"]:
            obs,*_=env.step(act)
        phys=env.sim.get_state().flatten()
        state=base.state_vector(obs)
        images=render(env)
        assert np.max(np.abs(phys-ctx["ref_physics"]))<1e-7
        assert np.max(np.abs(state-ctx["ref_state"]))<.001
        assert all(np.array_equal(img,ref) for img,ref in zip(images,ctx["ref_frames"]))
        rob=env.robots[0]
        g=env.geometry()
        c=ctx["color"]; k=env.order.index(c)
        assert all(g["stack_each"][:k]) and env._check_grasp(rob.gripper,env.blocks[c])
        slot=np.array(env.slot_by_color[c]); nearest_other=min(np.linalg.norm(np.array(g["positions"][p])[:2]-slot) for p in env.order if p!=c)
        # No other block's centre occupies this slot. A successful physical placement
        # with the supporting tower undisturbed is a separate feasibility requirement.
        assert nearest_other > np.linalg.norm(np.array(env.cfg["slot_size"])/2)
        start_hash=base.digest([phys,rob.gripper.current_action.copy(),env.sim.data.ctrl.copy(),
                                env.sim.data.qacc_warmstart.copy(),state,*images])
        return env,obs,images,start_hash,float(nearest_other*1000)
    except BaseException:
        env.close()
        raise

class Trial(SmoothCollector):
    """Reuse the collector's physical OSC path and move primitives without resetting the env."""
    def __init__(self,env,obs,color,goal,video):
        self.env,self.obs,self.color,self.goal,self.fps=env,obs,color,goal,HZ
        self.video=video
        self.k=env.order.index(color)
        self.xy=np.array(env.slot_by_color[color] if goal=="slot" else env.center)
        self.table=env.cfg["table_z"]
        self.initial_width=np.abs(obs["robot0_gripper_qpos"]).sum()*1000
        self.support_z=self.table+env.half[2] if goal=="slot" else self.pos(env.order[self.k-1])[2]+2*env.half[2]
        self.steps=[]
        self.stable_window=[]
        self.first=None
        self.phase="model"
        self.init_pile=np.array([self.pos(p) for p in env.order[:self.k]])
        self.peak_pile_shift=0.

    def step(self,action,frames=None):
        if self.video is not None and len(self.steps)%2==0:
            images=render(self.env) if frames is None else frames
            self.video.append_data(np.concatenate([im[::2,::2] for im in images],axis=1))
        self.obs,*_=self.env.step(action)
        g=self.env.geometry(); p=np.array(g["positions"][self.color])
        pile_ok=all(g["stack_each"][:self.k])
        pile=np.array([g["positions"][n] for n in self.env.order[:self.k]])
        self.peak_pile_shift=max(self.peak_pile_shift,float(np.linalg.norm(pile-self.init_pile,axis=1).max()*1000))
        obj=self.env.blocks[self.color]
        held=bool(self.env.check_contact(self.env.robots[0].gripper,obj))
        supported=bool(self.env.check_contact(obj,"table_collision") or any(self.env.check_contact(obj,self.env.blocks[n]) for n in self.env.order if n!=self.color))
        strict=bool(pile_ok and g[self.goal+"_each"][self.k])
        row=dict(x=float(p[0]),y=float(p[1]),z=float(p[2]),xy_mm=float(np.linalg.norm(p[:2]-self.xy)*1000),
                 dz_mm=float((p[2]-self.support_z)*1000),held=held,supported=supported,pile_ok=bool(pile_ok),
                 strict=strict,open_cmd=float(action[-1]),width_mm=float(np.abs(self.obs["robot0_gripper_qpos"]).sum()*1000))
        self.steps.append(row)
        if held or not supported:
            self.stable_window.clear()
        else:
            self.stable_window.append((p,strict))
            self.stable_window=self.stable_window[-10:]
        if self.first is None and len(self.stable_window)==10 and max(np.linalg.norm(q-p) for q,_ in self.stable_window)<=.002:
            self.first=dict(step=len(self.steps),strict=all(v for _,v in self.stable_window))

    def expert(self, home, clear_route=False):
        name=self.color
        wrist=self.env.robots[0].controller.ee_ori_mat
        options=[Rotation.from_euler("z",k*np.pi/2).as_matrix() @ self.rot(name).T @ wrist for k in range(4)]
        orient=min(options,key=lambda m:Rotation.from_matrix(m @ home.T).magnitude())
        dest=np.r_[self.xy,self.support_z]
        if self.goal=="slot":
            if clear_route:
                # Approach from directly overhead with a few mm of clearance toward the
                # outside half of the same slot. All prior blocks remain in place.
                away=self.xy-np.array(self.env.center)
                dest[:2]+=away/np.linalg.norm(away)*.0028
                safe_z=max(self.init_pile[:,2])+.105
                self.path("lift_clear",np.r_[self.pos(name)[:2],safe_z],orient,1.,1.3,held=name)
                self.path("above",np.r_[dest[:2],safe_z],orient,1.,2.,held=name)
            else:
                self.path("transport",dest+[0,0,.035],orient,1.,3.5,held=name,peak=self.table+.06)
        else:
            self.path("transport",np.r_[self.xy,self.table+self.env.cfg["stack_hover_block_center_height_m"]],orient,1.,3.5,held=name)
        self.path("descend_place",dest+[0,0,.001],orient,1.,1.5,held=name)
        place=self.env.robots[0].controller.ee_pos.copy()
        for _ in range(22):
            grip=-1. if self.env.robots[0].gripper.current_action[0]<.2-1e-8 else 0.
            self.step(control(self.env,place,orient,grip))
        self.path("retreat",place+[0,0,.08],orient,0.,1.)
        self.hold("verify",place+[0,0,.08],orient,0.,14)

    def policy(self,ep,first_images):
        torch.manual_seed(base.META["seed"]+ep*10+self.k)
        for step in range(HORIZON):
            frames=None
            if step%10==0:
                frames=first_images if step==0 else render(self.env)
                noise=base.model.model.sample_noise((1,50,base.model.config.max_action_dim),"cuda")
                chunk=base.predict(base.model,base.pre,base.post,frames,base.state_vector(self.obs),base.prompts[self.goal],noise)
            self.step(np.clip(chunk[step%10],-1,1),frames)
            if self.first is not None:break

    def result(self):
        s=self.steps
        near=np.array([r["xy_mm"]<=20 for r in s],bool)
        attached=np.r_[True,[r["held"] for r in s]]
        lost=np.flatnonzero(attached[:-1]&~attached[1:])
        physically_open=any(r["width_mm"]>=self.initial_width+4 and n for r,n in zip(s,near))
        return dict(n_steps=len(s),near=bool(np.any(np.convolve(near.astype(int),np.ones(3),"valid")>=3)) if len(s)>=3 else False,
                    negative_at_goal=any(r["open_cmd"]<0 and n for r,n in zip(s,near)),opened_at_goal=bool(physically_open),
                    stable=self.first is not None,correct=bool(self.first and self.first["strict"]),
                    final_held=s[-1]["held"],final_xy_mm=s[-1]["xy_mm"],final_height_error_mm=s[-1]["dz_mm"],
                    min_xy_mm=min(r["xy_mm"] for r in s), min_abs_dz_near_mm=min([abs(r["dz_mm"]) for r,n in zip(s,near) if n],default=None),
                    last_pile_ok=s[-1]["pile_ok"],peak_pile_shift_mm=self.peak_pile_shift,
                    stable_frame=(self.first or {}).get("step"),loss_events=len(lost),initial_width_mm=float(self.initial_width),
                    trace=s)

def branch(ctx,kind,goal,variant=False):
    env,obs,imgs,initial_hash,clearance=start(ctx)
    video=None
    try:
        ep,c=ctx["ep"],ctx["color"]
        capture=ep in (50,109) and (kind=="policy" or ep==50)
        if capture:
            video=imageio.get_writer(OUT/f"{ep:03}_{c}_{kind}_{goal}{'_clear' if variant else ''}.mp4",fps=10,codec="libx264",quality=7)
        t=Trial(env,obs,c,goal,video)
        failure=None
        if kind=="expert":
            home=np.array(next(e for e in ctx["record"]["events"] if e["event"]=="observe_pose")["rotation"])
            try:t.expert(home,variant)
            except DemoFailure as exc:failure=str(exc)
        else:t.policy(ep,imgs)
        row=t.result()
        if kind=="expert":
            row["correct"]=bool(row["correct"] and failure is None and len(t.steps)>=10 and all(r["strict"] for r in t.steps[-10:]))
        return dict(ep=ep,color=c,frame=ctx["anchor"],kind=kind,goal=goal,clear_route=variant,
                    start_hash=initial_hash,nearest_other_center_to_slot_mm=clearance,error=failure,**row)
    finally:
        if video is not None:video.close()
        env.close()

def run(ep,color):
    dst=OUT/f"{ep:03}_{color}.json"
    if dst.exists():return
    ctx=get_context(ep,color)
    records=[]
    for goal in ["stack","slot"]:
        r=branch(ctx,"expert",goal)
        records.append(r)
        if not r["correct"] and goal=="slot":
            r=branch(ctx,"expert",goal,True)
            records.append(r)
    verified=all(any(r["goal"]==g and r["correct"] for r in records) for g in ["stack","slot"])
    if verified:
        for goal in ["stack","slot"]:records.append(branch(ctx,"policy",goal))
    assert len(set(r["start_hash"] for r in records))==1
    dst.write_text(json.dumps(dict(eligible=verified,branches=records),allow_nan=False))
    print("RESULT",ep,color,[(r["kind"],r["goal"],r["correct"],r["error"]) for r in records],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("episodes",nargs="*",type=int)
    args=parser.parse_args()
    for ep in args.episodes or SAMPLE:
        for color in ["wood","green"]:run(ep,color)
