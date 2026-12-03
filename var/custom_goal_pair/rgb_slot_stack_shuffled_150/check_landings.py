"""Replay the archived actions and measure the simultaneous final block geometry."""
import json
from pathlib import Path
from time import sleep, monotonic

import numpy as np
import pyarrow.parquet as pq

from lerobot.grad_project.simulation.panda_three_block_pair import COLORS, TASKS, layout, state_vector
from lerobot.grad_project.simulation.five_block_goal_pair import make_env

ROOT = Path('/mnt/sda1/lerobot_experiments/panda_rgb_shuffled_150_slot8_stack4')
OUT = Path(__file__).resolve().parent / 'replay_slot8_stack4'


def measure(seed):
    part=ROOT/'parts'/f'{seed:03}'
    scenes=json.loads((part/'meta/scenarios.json').read_text())
    data=pq.read_table(part/'data',columns=['episode_index','action','observation.state']).to_pandas()
    rows=[]
    for ei,task in enumerate(TASKS):
        cfg,_=layout(seed)
        env=make_env(task,seed,512,False,cfg)
        try:
            env.reset()
            for _ in range(15):
                obs,*_=env.step([0.,0.,0.,0.,0.,0.,-1.])
            block=data[data.episode_index==ei]
            actions=np.stack(block.action)
            ref=np.stack(block["observation.state"])
            assert len(actions)==scenes[ei]['frames']
            for i,act in enumerate(actions):
                if i%100==0 or i+1==len(actions):
                    np.testing.assert_allclose(state_vector(obs),ref[i],rtol=0,atol=1e-5)
                obs,*_=env.step(act)
            geo=env.geometry()
            assert geo[task]
            pts=np.array([geo['positions'][c] for c in COLORS])
            rot=np.array([env.sim.data.body_xmat[env.body_ids[c]].reshape(3,3) for c in COLORS])
            yaws=np.rad2deg(np.arctan2(rot[:,1,0],rot[:,0,0]))
            extents=np.abs(rot) @ env.half
            nominal=env.slots if task=='slot' else np.vstack([env.center,pts[:-1,:2]])
            row=dict(seed=seed,task=task,xyz_m=pts.tolist(),yaw_degrees=yaws.tolist(),
                     xy_errors_mm=((pts[:,:2]-nominal)*1000).tolist())
            if task=='slot':
                gaps=(np.diff(pts[:,1])-extents[:-1,1]-extents[1:,1])*1000
                assert (gaps>0).all()
                row['adjacent_y_clearance_mm']=gaps.tolist()
            else:
                row['layer_contacts']=[bool(env.check_contact(env.blocks[a],env.blocks[b]))
                                       for a,b in zip(COLORS[:-1],COLORS[1:])]
                assert all(row['layer_contacts'])
            saved = scenes[ei]["landing"]
            np.testing.assert_allclose(pts, saved["xyz_m"], rtol=0, atol=1e-6)
            assert np.linalg.norm(row["xy_errors_mm"],axis=1).max() <= scenes[ei]["placement_radius_mm"]
            rows.append(row)
        finally:
            env.close()
    (OUT/f'{seed:03}.json').write_text(json.dumps(rows))


def main():
    OUT.mkdir(exist_ok=True)
    pending=set(range(6))
    deadline=monotonic()+7200
    while pending:
        ready=[s for s in sorted(pending) if (ROOT/'parts'/f'{s:03}'/'meta/scenarios.json').exists()]
        for s in ready:
            if not (OUT/f'{s:03}.json').exists(): measure(s)
            pending.remove(s)
        if pending and not ready:
            if monotonic()>deadline: raise RuntimeError(f'Waiting for layouts {sorted(pending)}')
            sleep(5)
    rows=[r for f in sorted(OUT.glob('[0-9][0-9][0-9].json')) for r in json.loads(f.read_text())]
    summary={}
    for task in TASKS:
        task_rows=[r for r in rows if r['task']==task]
        errors=np.array([r['xy_errors_mm'] for r in task_rows])
        radial=np.linalg.norm(errors,axis=2)
        assert len(task_rows)==6 and np.all(errors.std(axis=0)>.05)
        angles=np.array([r['yaw_degrees'] for r in task_rows])
        summary[task]=dict(episodes=len(task_rows),mean_offset_mm=float(radial.mean()),max_offset_mm=float(radial.max()),
                           min_yaw_deg=float(angles.min()),max_yaw_deg=float(angles.max()),
                           xy_std_mm_by_color=errors.std(axis=0).tolist())
        if task=='slot':
            gaps=np.array([r['adjacent_y_clearance_mm'] for r in task_rows])
            summary[task]['minimum_edge_gap_along_y_mm']=float(gaps.min())
        else:
            summary[task]['supported_three_block_stacks']=sum(all(r['layer_contacts']) for r in task_rows)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


if __name__=='__main__':
    main()
