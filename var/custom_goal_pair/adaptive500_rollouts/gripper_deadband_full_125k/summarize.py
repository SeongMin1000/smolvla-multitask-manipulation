import csv
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
entries = [json.loads(p.read_text()) for p in sorted(root.glob('[0-9]*_0.[01].json'))]
keys = {(r['episode'], r['threshold']) for r in entries}
assert len(keys) == 20
for r in entries:
    mate = next(x for x in entries if x['episode'] == r['episode'] and x['threshold'] != r['threshold'])
    assert mate['first_chunk_hash'] == r['first_chunk_hash']
    with np.load(root/f"{r['episode']}_{r['threshold']:.1f}.npz") as f:
        assert len(f['goals']) == r['steps']
        assert f['actions'].shape == (r['steps'],7)
        assert r['steps']==3600 or r['success']
        if r['threshold']:
            grip = np.abs(f['actions'][:,-1])
            assert np.all((grip==0)|(grip>=.1))
colors=entries[0]['colors']
with (root/'episodes.csv').open('w') as stream:
    w=csv.writer(stream)
    w.writerow(['episode','task','deadband','steps','full_success']+[f'{c}_{a}_seconds' for c in colors for a in ['lift','place']])
    for r in entries:
        phases=zip(r['ordered_lift_step'],r['ordered_place_step'])
        w.writerow([r['episode'],r['task'],r['threshold'],r['steps'],r['success']]+[('' if t is None else (t+1)/20) for pair in phases for t in pair])
for threshold in [0.,.1]:
    for task in ['slot','stack','both']:
        subset=[r for r in entries if r['threshold']==threshold and (task=='both' or r['task']==task)]
        counts=[[sum(r[k][j] is not None for r in subset) for j in range(5)] for k in ['ordered_lift_step','ordered_place_step']]
        print(threshold,task,counts,sum(r['success'] for r in subset))
