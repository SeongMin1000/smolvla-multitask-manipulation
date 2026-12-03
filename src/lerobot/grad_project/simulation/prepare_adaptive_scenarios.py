"""Extend the approved138EP scripts to250EP per task with explicit angle quotas."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from lerobot.grad_project.simulation.generate_grid_scenarios import (
    COLORS, HEADERS, MICROS, read_csv, spaced_ring, validate_spacing,
)

ANGLES = (0, 20, 45, 75)


def assign_angles(rows, rng):
    """Every colour/zone sees all4angles; each colour has63/63/62/62 exposures."""
    result = [None]*len(rows)
    for color in COLORS:
        groups = [[i for i, r in enumerate(rows) if r[3] == color and r[4] == f'Z{z:02d}']
                  for z in range(1, 47)]
        for _ in range(1000):
            remaining = np.array([17, 17, 16, 16])  # beyond46 appearances per angle
            assignments = {}
            for g in rng.permutation(46):
                extra = len(groups[g])-4
                available = np.flatnonzero(remaining > 0)
                if len(available) < extra:
                    break
                chosen = rng.choice(available, extra, replace=False,
                                    p=remaining[available]/remaining[available].sum())
                remaining[chosen] -= 1
                assignments[g] = rng.permutation([0, 1, 2, 3, *chosen]).tolist()
            else:
                if np.any(remaining):
                    continue
                for g, values in assignments.items():
                    for index, angle in zip(groups[g], values, strict=True):
                        result[index] = ANGLES[angle]
                break
        else:
            raise RuntimeError('Could not balance angle quotas')
    return result


def validate(tasks, grid):
    assert len(tasks) == 2
    for t, rows in enumerate(tasks, 1):
        assert len(rows) == 1250
        assert [(r[0], r[2]) for r in rows] == [(e, o) for e in range(1,251) for o in range(1,6)]
        assert all(r[1] == f'Task {t}' and r[3] == COLORS[r[2]-1] and r[6] in ANGLES for r in rows)
        for i in range(0,len(rows),5):
            assert len({r[4] for r in rows[i:i+5]}) == 5
        for color in COLORS:
            rr = [r for r in rows if r[3] == color]
            assert sorted(Counter(r[6] for r in rr).values()) == [62,62,63,63]
            assert set(Counter(r[4] for r in rr).values()) <= {5,6}
            assert Counter(r[5] for r in rr) == Counter({m:50 for m in MICROS})
            for zone in {r[4] for r in rr}:
                assert {r[6] for r in rr if r[4] == zone} == set(ANGLES)
    for i in range(0,1250,5):
        assert not {r[4] for r in tasks[0][i:i+5]} & {r[4] for r in tasks[1][i:i+5]}
    return validate_spacing(tasks,grid,.075,.002)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('var/custom_goal_pair/scenarios_fixed_order_75mm_138ep'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=20261120)
    args=p.parse_args(); rng=np.random.default_rng(args.seed)
    grid=json.loads((args.source/'grid_snapshot.json').read_text())
    ids=[f'Z{i:02}' for i in range(1,47)]
    ring=spaced_ring(ids,grid,rng,.075,.002)
    extras=[]
    for count in [46,46,20]:
        offsets=rng.permutation(5)
        for base in rng.choice(46,count,replace=False):
            extras.append([(base+offset)%46 for offset in offsets])
    tasks=[]; hashes={}
    for t in [1,2]:
        source=args.source/f'Task{t}_138ep_Scenario.csv'
        rows=read_csv(source); original=[r.copy() for r in rows]
        hashes[source.name]=hashlib.sha256(source.read_bytes()).hexdigest()
        for ep, positions in enumerate(extras,139):
            for order,pos in enumerate(positions,1):
                zone=ids[ring[(pos+(23 if t==2 else 0))%46]]
                rows.append([ep,f'Task {t}',order,COLORS[order-1],zone,None])
        for color in COLORS:
            counts=Counter(r[5] for r in original if r[3]==color)
            micros=rng.permutation([m for m in MICROS for _ in range(50-counts[m])])
            indices=[i for i in range(690,1250) if rows[i][3]==color]
            for i,m in zip(indices,micros,strict=True):rows[i][5]=str(m)
        angles=assign_angles(rows,rng)
        rows=[r+[angle] for r,angle in zip(rows,angles,strict=True)]
        assert [r[:6] for r in rows[:690]]==original
        tasks.append(rows)
    spacing=validate(tasks,grid)
    args.output.mkdir(parents=True,exist_ok=False)
    for t,rows in enumerate(tasks,1):
        with (args.output/f'Task{t}_250ep_Scenario.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f);writer.writerow([*HEADERS,'블록 각도(도)']);writer.writerows(rows)
    (args.output/'grid_snapshot.json').write_text(json.dumps(grid,indent=2))
    (args.output/'validation_report.json').write_text(json.dumps(dict(seed=args.seed,passed=True,
        episodes_per_task=250,preserved_first_138=True,source_hashes=hashes,spacing=spacing,
        angle_counts_per_color={'0':63,'20':63,'45':62,'75':62},
        color_zone_counts=[5,6],micro_counts_per_color=50,all4angles_per_color_zone=True,
        same_ep_task_zone_overlap=0),indent=2))
    print(json.dumps(dict(output=str(args.output),passed=True,episodes=500)))


if __name__=='__main__':main()
