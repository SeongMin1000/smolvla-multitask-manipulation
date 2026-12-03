"""Diagnose registered expert-action replays. Contact is sampled at 30 Hz."""
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

from lerobot.grad_project.simulation import full_expert_replay as archive
from lerobot.grad_project.simulation.environment import SO101Environment
from lerobot.grad_project.simulation.random_task_rollouts import BASE, COLORS

OUT = Path(__file__).resolve().parent
CASES = json.loads((archive.OUT / 'cases.json').read_text())
CONFIG = json.loads((BASE/'ep353/config.json').read_text())
EVENTS = {}
for group, key in [('task1_paths_353_vs_120','event'), ('task2_paths_222_vs_120','r')]:
    for row in csv.DictReader((Path('var/research')/group/'cycles.csv').open()):
        if row['source'] == 'old':
            EVENTS[int(row['ep']),row['color'].lower()] = int(row[key])
SHIFTS = [(0,0),(-5,0),(5,0),(0,-5),(0,5),(-10,0),(10,0),(0,-10),(0,10)]
STATE = mujoco.mjtState.mjSTATE_INTEGRATION

def make_env():
    return SO101Environment(BASE/'ep353/scene.xml', CONFIG, False)

def runlen(mask):
    if not any(mask):return 0
    s = np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return int(max(s[1::2]-s[::2]))

def inspect(case):
    ep=case['episode']
    original=json.loads((archive.OUT/f'ep{ep}_trace.json').read_text())
    report=json.loads((archive.OUT/f'ep{ep}_result.json').read_text())
    raw=pq.read_table(archive.DATA/'data/chunk-000/file-000.parquet', columns=['frame_index','action','observation.state'],filters=[('episode_index','=',ep)]).to_pandas().sort_values('frame_index')
    a=np.stack(raw.action); obs=np.stack(raw['observation.state'])
    assert hashlib.sha256(a.astype('float32').tobytes()).hexdigest()==report['action_sha256']
    env=make_env(); fork=make_env(); realfk=make_env()
    env.reset(obs[0],case['blocks'])
    site=env.id('site','gripperframe')
    fixed=set();moving=set()
    for g in range(env.model.ngeom):
        name=mujoco.mj_id2name(env.model,mujoco.mjtObj.mjOBJ_GEOM,g) or ''
        if name.startswith('fixed_pad'): fixed.add(g)
        if name.startswith('moving_pad'): moving.add(g)
    def signal(e,bid,geom):
        bits=0
        for k in e.data.contact[:e.data.ncon]:
            if k.dist>.0005:continue
            if k.geom1==geom: other=k.geom2
            elif k.geom2==geom:other=k.geom1
            else:continue
            if other in fixed:bits |= 1
            elif other in moving:bits |= 2
        return e.data.xpos[bid].copy(),bits
    results=[]; prev_release=0;tick=0
    for order,color in enumerate(COLORS,1):
        end=EVENTS[ep,color]
        edges=np.flatnonzero(np.diff(np.r_[False,a[prev_release:end,5]<10,False]))
        closings=[int(i+prev_release) for i,j in zip(edges[::2],edges[1::2]) if j-i>6]
        assert len(closings)==1,(ep,color,closings)
        close=closings[0]; start=max(prev_release,close-54)
        stop=min(end+9,len(a)-1); prev_release=end
        while tick<start:env.step(a[tick]);tick+=1
        bid=env.id('body','block_'+color);gid=env.id('geom','block_'+color+'_geom')
        snapshot=np.empty(mujoco.mj_stateSize(env.model,STATE));mujoco.mj_getState(env.model,env.data,snapshot,STATE)
        arr=[];start_xyz=env.data.xpos[bid].copy();initial=np.array(case['blocks'][color]['position'])
        for f in range(start,stop+1):
            pos,bits=signal(env,bid,gid)
            if f>0:
                np.testing.assert_allclose(pos,original[f-1]['blocks'][color],atol=1e-7,rtol=0)
                assert (bits==3)==original[f-1]['bilateral'][color]
            if f==close:
                realfk.set_pose(obs[f]);dxyz=(env.data.site_xpos[site]-realfk.data.site_xpos[site])*1000
                drift=float(np.linalg.norm(pos[:2]-initial[:2])*1000)
            arr.append([f,round(float(a[f,5]),2),round(float(obs[f,5]),2),round(float(env.state()[5]),2),round(float(pos[2])*1000,3),bits])
            env.step(a[f]);tick+=1
        arr=np.asarray(arr)
        # Height and contact jointly, from approach through release. All 100 labels must match the archived whole-episode lift.
        use=(arr[:,0]<=end); h=arr[use,4]; b=arr[use,5].astype(int)
        liftmask=(h>35)&(b==3);duration=runlen(liftmask)
        success=duration>=10
        assert success==(report['lift_s'][color] is not None),(ep,color,duration,report['lift_s'][color])
        category='success' if success else ('none' if not b.any() else 'single' if not np.any(b==3) else 'brief' if liftmask.any() else 'ground')
        okprev=any(r['category']=='success' for r in results)
        result=dict(id=f'{ep}-{color}',episode=ep,task=case['task'],color=color,order=order,start=start,close=close,release=end,stop=stop,
                    category=category,priorSuccess=okprev,peak=float(h.max()),longest=duration,bothFrames=int((b==3).sum()),
                    firstContact=int(arr[use][np.flatnonzero(b)[0],0]) if b.any() else None,
                    firstBoth=int(arr[use][np.flatnonzero(b==3)[0],0]) if np.any(b==3) else None,
                    peakFrame=int(arr[use][np.argmax(h),0]),initialDrift=round(drift,2),
                    fkDiff=[round(float(v),2) for v in dxyz],series=arr.tolist(),sens=[])
        if not success:
            result['forkAlreadyTouching']=bool(arr[0,5])
            for dx,dy in SHIFTS:
                mujoco.mj_setState(fork.model,fork.data,snapshot,STATE)
                q=fork.block_joints[color]
                fork.data.qpos[q:q+2]+=np.array([dx,dy])/1000
                bits_high=[]
                for f in range(start,end):
                    fork.step(a[f]);v,side=signal(fork,bid,gid)
                    if not dx and not dy: np.testing.assert_allclose(v,original[f]['blocks'][color],atol=1e-7,rtol=0)
                    bits_high.append(side==3 and v[2]>.035)
                consec=runlen(bits_high)
                if not dx and not dy: assert consec==duration
                result['sens'].append([dx,dy,consec])
        results.append(result)
    for e in (env,fork,realfk):e.close()
    return results

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as pool: rows=[x for group in pool.map(inspect,CASES) for x in group]
    failed=[r for r in rows if r['category']!='success']
    controls=[r for r in rows if (r['episode'],r['color']) in [(0,'red'),(353,'red')]]
    selected=failed+controls
    with (OUT/'all_trials.csv').open('w',encoding='utf-8-sig',newline='') as f:
        cols=['episode','task','order','color','category','priorSuccess','close','release','peak','longest','bothFrames','firstContact','firstBoth','initialDrift','fkDiff','n_rescue']
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for r in rows:w.writerow({**{k:r[k] for k in cols[:-1]},'n_rescue':sum(z[2]>=10 for z in r['sens']) if r['sens'] else ''})
    audit={'total':len(rows),'counts':dict(Counter(r['category'] for r in rows)),'failed':len(failed),'after_prior':sum(r['priorSuccess'] for r in failed),'middle':sum(r['order']>1 for r in failed),'any_shift':sum(any(z[2]>=10 for z in r['sens']) for r in failed),'forkTouching':sum(r['forkAlreadyTouching'] for r in failed),'perTask':{str(t):sum(r['task']==t for r in failed) for t in (1,2)}}
    print(audit,flush=True)
    for r in failed:print(r['task'],r['episode'],r['color'],r['category'],r['longest'],round(r['peak']),r['initialDrift'],[(x,y) for x,y,n in r['sens'] if n>=10],flush=True)
    (OUT/'analysis.json').write_text(json.dumps({'summary':audit,'cases':selected},separators=(',',':')))
