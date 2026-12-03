"""Read-only audit of complete adaptive five-block raw collections."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from lerobot.grad_project.simulation.convert_five_block_to_lerobot import CAMERAS, ORDER, checked_record


def audit(source, report):
    protocol = json.loads((source / 'protocol.json').read_text())
    accepted = json.loads((source / 'accepted.json').read_text())
    summary = json.loads((source / 'summary.json').read_text())
    config = json.loads((source / 'scene_config.json').read_text())
    assert protocol['fps'] == 20 and protocol['image_size'] == 512
    assert len(accepted) == len(set(accepted)) == 500
    assert accepted == [r['file'] for r in summary if r['success']]
    for name, digest in protocol['source_sha256'].items():
        assert hashlib.sha256((source / 'source_snapshot' / name).read_bytes()).hexdigest() == digest
    plans = {}
    for i, task in enumerate(('slot', 'stack'), 1):
        path = source / f'Task{i}_250ep_Scenario.csv'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == protocol['csv_sha256'][i-1]
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.reader(stream))[1:]
        assert len(rows) == 1250
        for ep in range(1, 251):
            plans[task, ep] = [[int(r[0]), r[1], int(r[2]), *r[3:6], int(r[6])]
                               for r in rows[(ep-1)*5:ep*5]]
    seen, reports = set(), []
    for name in accepted:
        assert Path(name).name == name
        with h5py.File(source / name) as f:
            record, end = checked_record(f)
            key = (record['task'], record['episode_plan']['episode'])
            assert key not in seen and record['episode_plan']['rows'] == plans[key]
            seen.add(key)
            assert json.loads(f.attrs['config']) == config
            n = record['frames']
            assert n - end == 100
            assert record['order'] == ORDER and record['spawn_layout'] == record['episode_plan']['layout']
            xyz0 = np.array([record['spawn_layout'][c]['xy'] for c in ORDER])
            distances = np.linalg.norm(xyz0[:, None] - xyz0[None], axis=2)
            assert distances[np.triu_indices(5, 1)].min() >= .075
            physics = f['physics'][:]
            assert len(physics) == n and np.isfinite(physics).all()
            np.testing.assert_allclose(np.diff(physics[:, 0]), .05, atol=1e-8, rtol=0)
            geometry = json.loads(f['geometry_json'][()])
            assert len(geometry) == n
            tail = geometry[end:]
            assert all(g[record['task']] for g in tail)
            xyz = np.array([[g['positions'][c] for c in ORDER] for g in tail])
            assert np.linalg.norm(xyz - xyz[0], axis=2).max() <= .002
            assert np.linalg.norm(xyz[-1] - tail[-1]['eef_xyz'], axis=1).min() >= .10
            lifts = [e for e in record['events'] if e['event'] == 'lift']
            placed = [e for e in record['events'] if e['event'] == 'placed_and_returned']
            assert [e['color'] for e in lifts] == [e['color'] for e in placed] == ORDER
            previous = -1
            for lift, place in zip(lifts, placed, strict=True):
                assert previous < lift['frame'] < place['frame'] <= end
                previous = place['frame']
            for cam in CAMERAS.values():
                ds = f[f'obs/{cam}']
                assert ds.shape == (n, 512, 512, 3)
                assert all(ds[i].std() > 1 for i in (0, n//2, n-1))
            reports.append(dict(file=name, task=key[0], episode=key[1], frames=n, train_frames=end))
        if len(reports) % 25 == 0:
            print(f'Audited {len(reports)}/500', flush=True)
    assert seen == set(plans)
    result = dict(passed=True, episodes=reports, count=500, fps=20,
                  train_frames=sum(r['train_frames'] for r in reports),
                  scope='all raw numeric/timing/goals/coverage; three RGB frames per camera; full RGB check at conversion',
                  replay='not rerun; original hashed collector enforced identical physics/RGB trajectories')
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2))
    print(json.dumps({k:v for k,v in result.items() if k != 'episodes'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    audit(args.source, args.report)
