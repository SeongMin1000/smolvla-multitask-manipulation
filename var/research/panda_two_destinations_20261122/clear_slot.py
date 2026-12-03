"""A single additional scripted slot approach for scenes whose tower obstructed the usual wrist orientation."""
import argparse
import json
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
from scipy.spatial.transform import Rotation
import run
from confirm import stable_correct,extend

OUT=run.OUT
FINAL=OUT/'confirmed'
AUDIT=OUT/'clearance'
AUDIT.mkdir(exist_ok=True)

def tangent(ctx):
    ep,c=ctx['ep'],ctx['color']
    env,obs,frames,h,dist=run.start(ctx)
    video=None
    try:
        if ep in (50,109):
            video=imageio.get_writer(AUDIT/f'{ep:03}_{c}_expert_tangent.mp4',fps=10,codec='libx264',quality=7)
        t=run.Trial(env,obs,c,'slot',video)
        rob=env.robots[0]
        # Place at a square-equivalent yaw with the two fingers opening along table X.
        # The closest face of the centre pile borders the green slot along table Y.
        ori=rob.controller.ee_ori_mat.copy()
        axis=env.sim.data.xaxis[env.sim.model.joint_name2id(rob.gripper.joints[0])].copy()
        local_axis=ori.T@axis
        rot=t.rot(c).copy()
        options=[Rotation.from_euler('z',k*np.pi/2).as_matrix()@rot.T@ori for k in range(4)]
        # Prefer the nearer symmetric wrist solution among equally well-aligned faces.
        home=np.array(next(x for x in ctx['record']['events'] if x['event']=='observe_pose')['rotation'])
        orient=min(options,key=lambda r:(round(abs((r@local_axis)[1]),5),Rotation.from_matrix(r@home.T).magnitude()))
        d=np.r_[t.xy,t.support_z]
        d[1]+=.0025*np.sign(t.xy[1]-env.center[1])
        z=t.init_pile[:,2].max()+.105
        err=None
        try:
            t.path('lift_clear',np.r_[t.pos(c)[:2],z],ori,1.,1.3,held=c)
            t.path('above',np.r_[d[:2],z],orient,1.,2.5,held=c)
            t.path('descend_place',d+[0,0,.001],orient,1.,2.,held=c)
            place=rob.controller.ee_pos.copy()
            for _ in range(22):
                grip=-1. if rob.gripper.current_action[0]<.2-1e-8 else 0.
                t.step(run.control(env,place,orient,grip))
            t.path('retreat',place+[0,0,.10],orient,0.,1.5)
            t.hold('verify',place+[0,0,.10],orient,0.,14)
        except run.DemoFailure as exc:err=str(exc)
        r=t.result()
        r['correct']=bool(err is None and stable_correct(t.steps))
        return dict(ep=ep,color=c,frame=ctx['anchor'],kind='expert',goal='slot',clear_route='tangent',
                    start_hash=h,nearest_other_center_to_slot_mm=dist,error=err,**r)
    finally:
        if video is not None:video.close()
        env.close()

def finish(f):
    d=json.loads(f.read_text())
    dest=AUDIT/f.name
    if dest.exists():return
    b=d['branches'][0]
    if not d['eligible'] and any(r['kind']=='expert' and r['goal']=='stack' and r['correct'] for r in d['branches']):
        ctx=run.get_context(b['ep'],b['color'])
        test=tangent(ctx)
        d['branches'].append(test)
        if test['correct']:
            d['eligible']=True
            for goal in ('stack','slot'):
                r=run.branch(ctx,'policy',goal)
                if r['stable'] and not r['correct'] and r['n_steps']<run.HORIZON:
                    r=extend(ctx,goal,r)
                else:
                    r['confirmed_frame']=r['stable_frame'] if r['correct'] else None
                    r['extended']=False
                d['branches'].append(r)
        print('SIDE APPROACH',f.stem,test['correct'],test['error'],flush=True)
    assert len(set(r['start_hash'] for r in d['branches']))==1
    dest.write_text(json.dumps(d,allow_nan=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    import time
    while True:
        for f in sorted(FINAL.glob('[0-9][0-9][0-9]_*.json')):
            try:finish(f)
            except json.JSONDecodeError:continue
        if not args.watch or len(list(AUDIT.glob('*.json')))==20:break
        time.sleep(3)
