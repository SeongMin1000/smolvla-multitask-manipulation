"""Confirm slot geometry for a half-second after release, including transient tower contact."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import imageio.v2 as imageio
import run

OUT=Path(__file__).resolve().parent
FINAL=OUT/'confirmed'
FINAL.mkdir(exist_ok=True)

def stable_correct(trace):
    if len(trace)<10:return False
    tail=trace[-10:]
    p=np.array([[r['x'],r['y'],r['z']] for r in tail])
    return all(r['strict'] and r['supported'] and not r['held'] for r in tail) and np.linalg.norm(p-p[-1],axis=1).max()<=.002

def extend(ctx,goal,ref):
    ep,c=ctx['ep'],ctx['color']
    env,obs,frames,h,clearance=run.start(ctx)
    writer=None
    try:
        assert h==ref['start_hash']
        if ep in (50,109):
            writer=imageio.get_writer(FINAL/f'{ep:03}_{c}_policy_{goal}.mp4',fps=10,codec='libx264',quality=7)
        trial=run.Trial(env,obs,c,goal,writer)
        torch.manual_seed(run.base.META['seed']+ep*10+trial.k)
        passed=False
        for t in range(run.HORIZON):
            inp=None
            if t%10==0:
                inp=frames if t==0 else run.render(env)
                noise=run.base.model.model.sample_noise((1,50,run.base.model.config.max_action_dim),'cuda')
                chunk=run.base.predict(run.base.model,run.base.pre,run.base.post,inp,run.base.state_vector(trial.obs),run.base.prompts[goal],noise)
            trial.step(np.clip(chunk[t%10],-1,1),inp)
            if t<len(ref['trace']):
                r0,r1=ref['trace'][t],trial.steps[-1]
                assert max(abs(r0[key]-r1[key]) for key in ['x','y','z','width_mm','open_cmd'])<1e-4
            if stable_correct(trial.steps):
                passed=True;break
            if trial.first and (t+1)>=trial.first['step']+20:break
        result=trial.result()
        result.update(correct=bool(passed),confirmed_frame=len(trial.steps) if passed else None)
        return {**ref,**result,'extended':True}
    finally:
        if writer is not None:writer.close()
        env.close()

def run_one(path):
    dst=FINAL/path.name
    if dst.exists():return
    raw=json.loads(path.read_text())
    branches=raw['branches']
    ctx=None
    for b in branches:
        if b['kind']=='expert':
            b['correct']=bool(b['error'] is None and stable_correct(b['trace']))
    eligible=all(any(b['kind']=='expert' and b['goal']==goal and b['correct'] for b in branches) for goal in ('slot','stack'))
    if eligible:
        for goal in ('slot','stack'):
            i=next((i for i,b in enumerate(branches) if b['goal']==goal and b['kind']=='policy'),None)
            if i is None:
                ctx=ctx or run.get_context(branches[0]['ep'],branches[0]['color'])
                i=len(branches)
                branches.append(run.branch(ctx,'policy',goal))
            b=branches[i]
            if b['stable'] and not b['correct'] and b['n_steps']<run.HORIZON:
                ctx=ctx or run.get_context(b['ep'],b['color'])
                b=extend(ctx,goal,b)
                branches[i]=b
            else:
                b['confirmed_frame']=b['stable_frame'] if b['correct'] else None
                b['extended']=False
    assert len(set(r['start_hash'] for r in branches))==1
    dst.write_text(json.dumps(dict(eligible=eligible,branches=branches),allow_nan=False))
    print('CONFIRMED',path.stem,eligible,[(r['goal'],r['correct'],r.get('extended')) for r in branches if r['kind']=='policy'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    import time
    while True:
        for f in sorted(OUT.glob('[0-9][0-9][0-9]_*.json')):
            # Source files are written by independent episode workers.
            try:run_one(f)
            except json.JSONDecodeError:continue
        if not args.watch or len(list(FINAL.glob('*.json')))==20:break
        time.sleep(3)
