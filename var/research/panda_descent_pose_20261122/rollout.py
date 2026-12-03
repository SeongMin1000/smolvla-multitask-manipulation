"""Change wrist orientation only after the original Task1 transport finishes."""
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
spec = importlib.util.spec_from_file_location("preceding_grasp_study", OUT.parent/"panda_grasp_angle_20261122/run.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
base, control = previous.base, previous.control
COLORS = previous.COLORS
PREP = 42
HORIZON = 360
TABLE_MARGIN = .020

def cam_images(env):
    return [env.sim.render(width=512,height=512,camera_name=c)[::-1].copy() for c in base.CAMERAS]

def create_env(ep,record):
    cfg=base.RUN/f'train/rollout_150000/config_{ep:03d}.json'
    env=base.make_env('slot',record['seed'],512,True,cfg)
    env.set_episode_plan(record['episode_plan'])
    obs=env.reset()
    for cam in base.CAMERAS:
        env._observables[cam+'_image'].set_enabled(False)
    return env,obs

def rotation(axis,theta):
    k=np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
    return np.eye(3)+np.sin(theta)*k+(1-np.cos(theta))*(k@k)

def start_states(ep):
    e=base.entries[ep]
    assert e['task']=='slot' and e['split']=='validation'
    with h5py.File(Path(base.META['raw_source'])/e['source_file']) as f:
        record=json.loads(f.attrs['record'])
        phase=f['phase'][:]
        color=f['color'][:]
        anchors={int(np.flatnonzero((phase==b'descend_place')&(color==c.encode()))[0]):c for c in COLORS}
        actions=f['action'][:max(anchors)+1]
        env,obs=create_env(ep,record)
        snapshots={}
        try:
            for i in range(max(anchors)+1):
                if i in anchors:
                    c=anchors[i]
                    p=env.sim.get_state().flatten().copy()
                    assert np.max(np.abs(p-f['physics'][i]))<1e-6,(ep,c,'physics')
                    assert np.max(np.abs(base.state_vector(obs)-f['state'][i]))<.001
                    images=cam_images(env)
                    mae=max(np.abs(a.astype(float)-f['obs/'+name+'_image'][i]).mean() for a,name in zip(images,base.CAMERAS))
                    assert mae<1,(ep,c,'images',mae)
                    data=env.sim.data
                    snapshots[c]=dict(physics=p,ctrl=data.ctrl.copy(),warm=data.qacc_warmstart.copy(),
                                      jaw=env.robots[0].gripper.current_action.copy(),anchor=i,
                                      state=base.state_vector(obs).copy(),images=images,source_mae=float(mae),
                                      sim_hash=base.digest([p,env.robots[0].gripper.current_action.copy(),*images]))
                if i<max(anchors):obs,*_=env.step(actions[i])
        finally:env.close()
    return record,snapshots

def trial(ep,color,condition,record,snap):
    env,_=create_env(ep,record)
    video=None
    try:
        env.sim.set_state_from_flattened(snap['physics'])
        env.sim.data.ctrl[:]=snap['ctrl']
        env.sim.forward()
        env.sim.data.qacc_warmstart[:]=snap['warm']
        robot=env.robots[0]
        robot.gripper.current_action=snap['jaw'].copy()
        robot.controller.update(force=True)
        obs=env._get_observations(force_update=True)
        assert np.max(np.abs(base.state_vector(obs)-snap['state']))<.001
        imgs=cam_images(env)
        branch_hash=base.digest([env.sim.get_state().flatten(),robot.gripper.current_action.copy(),*imgs])
        restore_mae=max(np.abs(a.astype(float)-b).mean() for a,b in zip(imgs,snap['images']))
        assert restore_mae<1,(ep,color,'restored vs replayed image MAE',restore_mae)
        k=COLORS.index(color)
        block=env.blocks[color]
        pos=lambda:env.sim.data.body_xpos[env.body_ids[color]].copy()
        held=lambda:bool(env.check_contact(robot.gripper,block))
        supported=lambda:bool(env.check_contact(block,'table_collision') or any(env.check_contact(block,env.blocks[c]) for c in COLORS if c!=color))
        assert held() and not supported()
        slot=np.array(env.slot_by_color[color])
        center=np.array(env.center)
        direction=(center-slot)/np.linalg.norm(center-slot)
        point=pos()
        table_rest=env.cfg['table_z']+env.half[2]
        assert np.linalg.norm(point[:2]-slot)<.008 and point[2]>table_rest+.023,(ep,color,point,slot)
        start_ori=robot.controller.ee_ori_mat.copy()
        start_tilt=previous.pitch(start_ori)
        down=np.array([0.,0.,-1.])
        axis=np.cross(down,start_ori[:,2])
        assert np.linalg.norm(axis)>.03
        axis/=np.linalg.norm(axis)
        target=start_tilt if condition=='native' else float(condition)
        delta=np.deg2rad(target-start_tilt)
        offset=start_ori.T@(point-robot.controller.ee_pos)
        if ep==27 and color=='red':
            video=imageio.get_writer(OUT/f'red27_{condition}.mp4',fps=10,codec='libx264',quality=7)
        def video_step(t,images=None):
            if video is not None and t%2==0:
                images=cam_images(env) if images is None else images
                video.append_data(np.concatenate([im[::2,::2] for im in images],axis=1))
        prep=[]
        for t in range(PREP):
            video_step(t)
            u=min((t+1)/30,1.)
            progress=u*u*(3-2*u)
            ori=rotation(axis,delta*progress)@start_ori
            goal=point-ori@offset
            obs,*_=env.step(control(env,goal,ori,1.))
            prep.append([*pos().tolist(),int(held()),int(supported())])
        hand=pos()
        err=np.linalg.norm(hand-point)*1000
        final_ori=robot.controller.ee_ori_mat.copy()
        attitude_error=np.degrees(np.arccos(np.clip((np.trace(ori.T@final_ori)-1)/2,-1,1)))
        ok=all(h[3] and not h[4] for h in prep[-5:]) and err<3 and attitude_error<3
        seed=base.META['seed']+ep*10+k
        result=dict(ep=ep,color=color,condition=condition,seed=seed,anchor=snap['anchor'],
                    initial_hash=branch_hash,
                    replay_hash=snap['sim_hash'],source_mae=snap['source_mae'],restore_mae=restore_mae,
                    slot=slot.tolist(),center=center.tolist(),table_rest=table_rest,initial=point.tolist(),handoff=hand.tolist(),
                    native_pitch=start_tilt,actual_pitch=previous.pitch(final_ori),attitude_error=attitude_error,
                    prep_shift_mm=err,prep_inward_mm=(hand[:2]-point[:2])@direction*1000,
                    prep_peak_shift_mm=np.linalg.norm(np.array(prep)[:,:3]-point,axis=1).max()*1000,
                    ready=bool(ok),trace=[])
        if not ok:return result
        torch.manual_seed(seed)
        obs_frames=cam_images(env)
        stable=[]
        for t in range(HORIZON):
            frames=None
            if t%10==0:
                frames=obs_frames if t==0 else cam_images(env)
                noise=base.model.model.sample_noise((1,50,base.model.config.max_action_dim),'cuda')
                chunk=base.predict(base.model,base.pre,base.post,frames,base.state_vector(obs),base.entries[ep]['prompt'],noise)
            video_step(PREP+t,frames)
            a=np.clip(chunk[t%10],-1,1)
            obs,*_=env.step(a)
            p=pos();grip=held();support=supported()
            result['trace'].append([*p.tolist(),int(grip),int(support),float(a[-1]),float(np.ptp(obs['robot0_gripper_qpos']))])
            if grip or not support:stable.clear()
            else:stable.append(p)
            if len(stable)>=10 and np.max(np.linalg.norm(np.array(stable[-10:])-p,axis=1))<=.002:
                break
        result['settled']=bool(len(stable)>=10 and np.max(np.linalg.norm(np.array(stable[-10:])-p,axis=1))<=.002)
        result['strict_slot']=bool(env.geometry()['slot_each'][k])
        return result
    finally:
        if video is not None:video.close()
        env.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--episodes',type=int,nargs='+',default=base.ids[:5])
    parser.add_argument('--conditions',nargs='+',default=['native','0','12','25','40','-25'])
    args=parser.parse_args()
    for ep in args.episodes:
        record,contexts=start_states(ep)
        for c in COLORS:
            for cond in args.conditions:
                f=OUT/f'{ep:03}_{c}_{cond}.json'
                if f.exists():continue
                r=trial(ep,c,cond,record,contexts[c])
                f.write_text(json.dumps(r,allow_nan=False))
                print('RESULT',ep,c,cond,'ready',r['ready'],'pose_shift_mm',round(r['prep_shift_mm'],2),'steps',len(r['trace']),
                      'strict',r.get('strict_slot'),flush=True)
