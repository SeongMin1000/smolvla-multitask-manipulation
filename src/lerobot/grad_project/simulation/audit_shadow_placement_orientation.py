"""Secondary orientation audit: replay saved commands and verify identical states.

Original placement metric deliberately retained. Flat placement adds <=15deg tilt
of the cuboid's short-axis normal to the original five-second placement test.
This audit was added after seeing side-standing blocks in layout6 soft Task1.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from lerobot.grad_project.simulation.environment import SO101Environment
from lerobot.grad_project.simulation.random_task_rollouts import BASE, COLORS, save
from lerobot.grad_project.simulation.shadow_task_rollouts import OUT, SCENE


def audit(job):
    condition, case = job
    stem = f'layout{case["layout"]:02d}_task1'
    trace = json.loads((OUT/condition/(stem+'_trace.json')).read_text())
    folder = SCENE if condition == 'soft' else BASE/'ep353'
    e = SO101Environment(folder/'scene.xml', json.loads((folder/'config.json').read_text()), render=False)
    angles = []
    try:
        e.reset(case['state'], case['blocks'])
        gids = [e.id('geom', 'block_'+c+'_geom') for c in COLORS]
        for row in trace:
            e.step(row['command'])
            np.testing.assert_array_equal(e.state(), np.array(row['state']))
            for c, position in e.block_positions().items():
                np.testing.assert_array_equal(position, row['blocks'][c])
            z = np.abs(e.data.geom_xmat[gids].reshape(5,3,3)[:,2,2])
            angles.append(np.degrees(np.arccos(np.clip(z,0,1))))
    finally:
        e.close()
    angles = np.array(angles)
    best, last = 0, 0
    for i in range(149,len(trace),15):
        segment = trace[i-149:i+1]
        count = 0
        for j,c in enumerate(COLORS):
            if (np.max(angles[i-149:i+1,j]) <= 15 and
                all(r['fully_inside'][c] and r['table'][c] and not r['touching'][c] for r in segment) and
                np.max(np.ptp(np.array([r['blocks'][c] for r in segment]),axis=0)) < .003):
                count += 1
        best, last = max(best,count),count
    result = {'condition':condition,'layout':case['layout'],'task':1,'best_flat_stable_separate_count':best,
              'final_flat_stable_separate_count':last,'final_tilt_deg':dict(zip(COLORS,angles[-1].tolist())),
              'recorded_state_and_block_positions_reproduced_exactly':True,'replayed_ticks':len(trace)}
    save(OUT/condition/(stem+'_orientation.json'),result)
    return result


def main():
    cases = json.loads((OUT/'cases.json').read_text())
    pending = [(c,case) for c in ['current','soft'] for case in cases]
    rows=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        while pending:
            available = [j for j in pending if (OUT/j[0]/f'layout{j[1]["layout"]:02d}_task1_result.json').exists()]
            if not available:
                time.sleep(10);continue
            for r in pool.map(audit,available):
                rows.append(r);print('AUDITED',r,flush=True)
            pending = [j for j in pending if j not in available]
    result = {'secondary_diagnostic':True,'added_after':'Observed side-standing blocks in soft layout6; not a predeclared primary endpoint.',
        'criterion':'Original placement stability plus cuboid short-axis normal within15degrees of vertical throughout5seconds. No color-slot accuracy claim.',
        'rows':rows}
    for c in ['current','soft']:
        subset=sorted([r for r in rows if r['condition']==c],key=lambda r:r['layout'])
        result[c]={'best_counts':[r['best_flat_stable_separate_count'] for r in subset],
                   'final_counts':[r['final_flat_stable_separate_count'] for r in subset],
                   'mean_best':float(np.mean([r['best_flat_stable_separate_count'] for r in subset])),
                   'mean_final':float(np.mean([r['final_flat_stable_separate_count'] for r in subset])),
                   'five_flat_runs':sum(r['best_flat_stable_separate_count']==5 for r in subset)}
    save(OUT/'orientation_audit.json',result)
    print('ORIENTATION AUDIT COMPLETE',result['current'],result['soft'],flush=True)


if __name__ == '__main__':
    main()
