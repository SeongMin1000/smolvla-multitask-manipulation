"""Pair vertical and oblique physical pickups before closed-loop Task1 handoff."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('postgrasp_reference', OUT.parent/'panda150k_postgrasp_prompt_20261122/run.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
from lerobot.grad_project.simulation.collect_custom_goal_pair import control
from robosuite.utils import transform_utils as T

COLORS = ['red','yellow','wood','green','blue']
Z = np.array([0.,0.,1.])

def pitch(rotation):
    return float(np.degrees(np.arccos(np.clip(-rotation[2,2],-1,1))))

def context(ep,color):
    entry=base.entries[ep]
    assert entry['task']=='slot' and entry['split']=='validation'
    with h5py.File(Path(base.META['raw_source'])/entry['source_file']) as f:
        pick=(f['color'][:]==color.encode())
        phase=f['phase'][:]
        anchor=int(np.flatnonzero(pick & (phase==b'descend_grasp'))[0])
        close=int(np.flatnonzero(pick & (phase==b'close'))[0])
        record=json.loads(f.attrs['record'])
        lift=next(r['frame'] for r in record['events'] if r['event']=='lift' and r['color']==color)
        return dict(demo=f['action'][:lift],lift_ref=f['state'][lift],lift_physics=f['physics'][lift],ep=ep,color=color,entry=entry,record=record,
                    physics=f['physics'][anchor],refstate=f['state'][anchor],
                    close_z=float(f['state'][close,2]),frame=anchor)

def trial(ctx,angle,capture=False,video=None):
    ep,color=ctx['ep'],ctx['color']
    k=COLORS.index(color)
    record=ctx['record']
    cfg=base.RUN/f'train/rollout_150000/config_{ep:03d}.json'
    env=base.make_env('slot',record['seed'],512,True,cfg)
    save_movie=(ep==base.ids[0] and color=='red' and angle>=0 and not capture) or video is not None
    writer=None
    try:
        env.set_episode_plan(record['episode_plan'])
        obs=env.reset()
        for cam in base.CAMERAS:env._observables[cam+'_image'].set_enabled(False)
        initial = env.sim.get_state().flatten().copy()
        env.sim.set_state_from_flattened(ctx['physics'])
        env.sim.forward()
        obs=env._get_observations(force_update=True)
        assert np.max(np.abs(base.state_vector(obs)-ctx['refstate']))<.001
        rob=env.robots[0]
        rob.controller.update(force=True)
        block=env.blocks[color]
        bid=env.body_ids[color]
        pos=lambda:env.sim.data.body_xpos[bid].copy()
        contact=lambda:bool(env.check_contact(rob.gripper,block))
        images=lambda:[env.sim.render(width=512,height=512,camera_name=c)[::-1].copy() for c in base.CAMERAS]
        if save_movie:writer=imageio.get_writer(str(video or (OUT/f'ep{ep}_{color}_{angle}.mp4')),fps=10,codec='libx264',quality=7)
        tick=0
        def move_step(a,frames=None):
            nonlocal obs,tick
            if writer is not None and tick%2==0:
                picture=images() if frames is None else frames
                writer.append_data(np.concatenate([im[::2,::2] for im in picture],axis=1))
            obs,*_=env.step(a)
            tick+=1
        start=pos()
        # Keep the native horizontal finger-closing axis in both branches, tilt
        # orthogonal to it with the palm on the side nearer the robot's base.
        actual=rob.controller.ee_ori_mat.copy()
        x=actual[:,0].copy();x[2]=0;x/=np.linalg.norm(x)
        y=np.cross(-Z,x)
        forward=start-rob.base_pos
        if y@forward<0:y=-y
        radians=np.deg2rad(angle)
        approach=np.sin(radians)*y-np.cos(radians)*Z
        rot=np.column_stack([x,np.cross(approach,x),approach])
        if angle==-2:
            rot=actual.copy()
            approach=rot[:,2].copy()
        intended=pitch(rot)
        assert np.isclose(np.linalg.det(rot),1.)
        goal=np.r_[start[:2],ctx['close_z']]
        # Approach the very same world-space grasp point along the tool axis.
        high=goal-approach*(.075/-approach[2])
        if angle==-1:
            env.sim.set_state_from_flattened(initial)
            env.sim.forward()
            for a in ctx['demo']:
                obs,*_=env.step(a)
            phys_err=np.max(np.abs(env.sim.get_state().flatten()-ctx['lift_physics']))
            if phys_err>1e-7:
                env.sim.set_state_from_flattened(ctx['lift_physics']);env.sim.forward()
                obs=env._get_observations(force_update=True)
            rob.controller.update(force=True)
            assert np.max(np.abs(base.state_vector(obs)-ctx['lift_ref']))<.001
            handoff=pos()
            score_angle=pitch(rob.controller.ee_ori_mat)
            close_angle=None
            close_pose=None
            heights=[handoff[2]-start[2]]
            ok=bool(heights[-1]>=.009 and contact())
        else:
            for _ in range(46):move_step(control(env,high,rot,-1.))
            for alpha in np.linspace(0,1,48):
                move_step(control(env,high+(goal-high)*alpha,rot,-1.))
            for _ in range(12):move_step(control(env,goal,rot,-1.))
            close_pose=rob.controller.ee_pos.copy()
            close_angle=pitch(rob.controller.ee_ori_mat)
            for _ in range(25):move_step(control(env,goal,rot,1.))
            heights=[];touch=[]
            for alpha in np.r_[np.linspace(0,1,20),np.ones(12)]:
                move_step(control(env,goal+.017*alpha*Z,rot,1.))
                heights.append(float(pos()[2]-start[2]));touch.append(contact())
            handoff=pos()
            score_angle=pitch(rob.controller.ee_ori_mat)
            ok=(min(heights[-6:])>=.009 and all(touch[-6:]) and abs(score_angle-intended)<=5)
        slot=np.array(env.slot_by_color[color]);center=np.array(env.center)
        axis=(center-slot)/np.linalg.norm(center-slot)
        def mark(p):
            return dict(xyz=p.tolist(),signed_mm=float((p[:2]-slot)@axis*1000),
                        slot_mm=float(np.linalg.norm(p[:2]-slot)*1000),center_mm=float(np.linalg.norm(p[:2]-center)*1000))
        row=dict(ep=ep,color=color,target_angle=angle,start_hash=hashlib.sha256(ctx['physics'].tobytes()).hexdigest(),
                 close_angle=close_angle,handoff_angle=score_angle,close_position_error_mm=(float(np.linalg.norm(close_pose-goal)*1000) if close_pose is not None else None),
                 intended_pitch=(intended if angle!=-1 else None),handoff_state=base.state_vector(obs).tolist(),
                 grasp_ok=bool(ok),lift_mm=float(heights[-1]*1000),handoff=mark(handoff),
                 slot=slot.tolist(),center=center.tolist(),tilt_heading_radial_cos=float(y[:2]@forward[:2]/np.linalg.norm(forward[:2])),trace=[])
        if not ok:
            row['outcome']='grasp_failed'
            return row
        if capture:
            return row,images(),base.state_vector(obs).copy()
        torch.manual_seed(base.META['seed']+ep*10+k)
        off=0;stable=[]
        for step in range(360):
            frames=None
            if step%10==0:
                frames=images()
                noise=base.model.model.sample_noise((1,50,base.model.config.max_action_dim),'cuda')
                a=base.predict(base.model,base.pre,base.post,frames,base.state_vector(obs),ctx['entry']['prompt'],noise)
            action=np.clip(a[step%10],-1,1)
            move_step(action,frames)
            p=pos()
            held=contact()
            on_table=bool(env.check_contact(block,'table_collision'))
            supported=on_table or any(env.check_contact(block,env.blocks[c]) for c in COLORS if c!=color)
            row['trace'].append([*p.tolist(),int(held),float(action[-1]),float(np.ptp(obs['robot0_gripper_qpos'])),int(on_table),int(supported)])
            off=0 if held else off+1
            if held or not supported:stable=[]
            else:stable.append(p)
            if len(stable)>=10 and np.max(np.linalg.norm(np.array(stable[-10:])-p,axis=1))<=.002:
                break
        settled=len(stable)>=10 and np.max(np.linalg.norm(np.array(stable[-10:])-p,axis=1))<=.002
        row['steps']=step+1
        row['end']=mark(p)
        row['strict_slot']=bool(env.geometry()['slot_each'][k])
        row['outcome']='timeout_holding' if contact() else 'timeout_unsettled'
        trace=np.array(row['trace'])
        if settled:
            detach=len(trace)-off
            row['release_step']=int(detach)
            row['release']=mark(trace[detach,:3])
            lo=max(0,detach-8);hi=min(detach+3,len(trace))
            jaw_at=float(trace[detach,5]);recent_min=float(trace[lo:detach+1,5].min())
            opening=bool(np.any(trace[lo:hi,4]<0) and trace[lo:hi,5].max()-recent_min>.001)
            row['opened_on_detach']=opening
            row['outcome']=('placed_slot' if row['strict_slot'] else 'released_elsewhere') if opening else 'lost_contact_without_opening'
            row['detach_jaw_mm']=jaw_at*1000
            # Last downward crossing of the 20 mm-above-resting-center plane while still in hand.
            z=np.r_[handoff[2],trace[:detach+1,2]]
            floor=start[2]+.020
            crossings=np.flatnonzero((z[:-1]>=floor)&(z[1:]<floor))
            if len(crossings):
                s=int(crossings[-1])
                if s==0 or trace[s-1,3]:
                    pp=handoff if s==0 else trace[s-1,:3]
                    alpha=(floor-z[s])/(z[s+1]-z[s])
                    row['descent20']=mark(pp+alpha*(trace[s,:3]-pp))
            # Also record the last transport apex before release, as an onset-of-descent landmark.
            if detach>0:
                h=np.r_[handoff[2],trace[:detach,2]]
                peak=int(np.argmax(h))
                row['apex']=mark(handoff if peak==0 else trace[peak-1,:3])
        return row
    finally:
        if writer is not None:writer.close()
        env.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--colors',nargs='+',default=COLORS)
    parser.add_argument('--episodes',type=int,nargs='+',default=base.ids[:5])
    parser.add_argument('--angles',type=int,nargs='+',default=[0,40])
    args=parser.parse_args()
    for color in args.colors:
        for ep in args.episodes:
            ctx=context(ep,color)
            for angle in args.angles:
                dest=OUT/f'{ep:03}_{color}_{angle}.json'
                if dest.exists():continue
                r=trial(ctx,angle)
                dest.write_text(json.dumps(r,allow_nan=False))
                print('RESULT',ep,color,angle,r['grasp_ok'],r['outcome'],round(r['handoff_angle'],1),round(r.get('end',{}).get('signed_mm',0),1),flush=True)
