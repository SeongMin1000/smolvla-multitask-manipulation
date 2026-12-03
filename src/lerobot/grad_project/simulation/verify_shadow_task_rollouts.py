"""Verify complete paired lighting trials and aggregate without selecting successes."""
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from lerobot.grad_project.simulation.random_task_rollouts import COLORS, metrics, save
from lerobot.grad_project.simulation.shadow_task_rollouts import OUT
from lerobot.grad_project.simulation.verify_random_task_rollouts import verify_video


def final_metrics(trace):
    segment = trace[-150:]
    separate = sum(
        all(r['fully_inside'][c] and r['table'][c] and not r['touching'][c] for r in segment)
        and np.max(np.ptp(np.array([r['blocks'][c] for r in segment]), axis=0)) < .003
        for c in COLORS)
    tower = 0
    for n in range(1, 6):
        if all(r['ordered_supported_tower'] >= n for r in segment):
            p = np.array([[r['blocks'][c] for c in COLORS[:n]] for r in segment])
            if np.max(np.ptp(p, axis=0)) < .003:
                tower = n
    return {'final_stable_separate_count': int(separate), 'final_stable_ordered_tower': tower}


def main():
    protocol = json.loads((OUT/'protocol.json').read_text())
    for name, expected in protocol['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
    cases = json.loads((OUT/'cases.json').read_text())
    rows, videos, firsts = [], [], {}
    for condition in ['current', 'soft']:
        folder = OUT/condition
        assert hashlib.sha256((folder/'cases.json').read_bytes()).hexdigest() == protocol['cases_sha256']
        for case in cases:
            for task in [1, 2]:
                stem = f'layout{case["layout"]:02d}_task{task}'
                result = json.loads((folder/(stem+'_result.json')).read_text())
                trace = json.loads((folder/(stem+'_trace.json')).read_text())
                reqs = json.loads((folder/(stem+'_requests.json')).read_text())
                assert len(trace) == 2700 and trace[-1]['time_s'] == 90
                assert [r['step'] for r in trace] == list(range(2700))
                assert np.isfinite(np.array([r['state']+r['command'] for r in trace])).all()
                for req in reqs:
                    assert req['task'] == protocol['prompts'][task-1]
                    chunk = np.array(req['chunk'])
                    assert chunk.shape == (50, 6) and np.isfinite(chunk).all()
                assert result['requests'] == len(reqs)
                for key, value in metrics(trace).items():
                    assert result[key] == value, (condition, stem, key)
                np.testing.assert_allclose(reqs[0]['state'], case['state'], atol=1e-5)
                firsts[(condition, case['layout'], task)] = reqs[0]
                rows.append(dict(result, condition=condition, **final_metrics(trace)))
                videos.append(folder/(stem+'.mp4'))
    image_hash_mismatches = []
    for case in cases:
        n = case['layout']
        for condition in ['current', 'soft']:
            a,b = [firsts[(condition,n,t)] for t in [1,2]]
            if a['image_hashes'] != b['image_hashes']:
                image_hash_mismatches.append({'condition':condition, 'layout':n,
                    'task1':a['image_hashes'], 'task2':b['image_hashes']})
            assert a['state'] == b['state']
        for task in [1,2]:
            a,b = [firsts[(c,n,task)] for c in ['current','soft']]
            assert a['state'] == b['state']
            assert a['image_hashes'] != b['image_hashes']
    with ThreadPoolExecutor(max_workers=2) as pool:
        checks = list(pool.map(verify_video, videos))
    summaries = {}
    for task in [1,2]:
        measure = 'best_stable_separate_count' if task == 1 else 'best_stable_ordered_tower'
        final_measure = 'final_stable_separate_count' if task == 1 else 'final_stable_ordered_tower'
        selected = {c: sorted([r for r in rows if r['condition']==c and r['task']==task],key=lambda r:r['layout'])
                    for c in ['current','soft']}
        a,b = [np.array([r[measure] for r in selected[c]]) for c in ['current','soft']]
        lifts = {c: [r['lifted_colors'] for r in selected[c]] for c in ['current','soft']}
        summaries[f'task{task}'] = {
            'metric':measure,'current':a.tolist(),'soft':b.tolist(),
            'mean_current':float(a.mean()),'mean_soft':float(b.mean()),
            'improved_layouts':(np.where(b>a)[0]+1).tolist(),
            'tied_layouts':(np.where(b==a)[0]+1).tolist(),
            'worse_layouts':(np.where(b<a)[0]+1).tolist(),
            'five_current':int(sum(a==5)),'five_soft':int(sum(b==5)),
            'lifted_colors':lifts,
            'per_color_lifts':{c:{color:sum(r['lift_s'][color] is not None for r in selected[c]) for color in COLORS} for c in selected},
            'final_stable':{c:[r[final_measure] for r in selected[c]] for c in selected},
            'final_mean':{c:float(np.mean([r[final_measure] for r in selected[c]])) for c in selected}}
    save(OUT/'results.json', rows)
    save(OUT/'summary.json', summaries)
    save(OUT/'verification.json',{'runs':40,'source_layout_hashes_match':True,
        'same_initial_states_all_pairs':True,
        'same_initial_images_across_tasks_within_lighting':not image_hash_mismatches,
        'initial_image_hash_mismatches':image_hash_mismatches,
        'repeat_render_diagnostic':json.loads((OUT/'renderer_repeat_check.json').read_text()),
        'lighting_images_differ_between_conditions':True,'recomputed_metrics_match':True,
        'finite_2700_tick_traces_50x6_chunks':True,'full_video_decode':checks})
    with (OUT/'results.csv').open('w') as f:
        fields=['condition','layout','task','lifted_colors','best_stable_separate_count','best_stable_ordered_tower',
                'final_stable_separate_count','final_stable_ordered_tower']
        writer=csv.DictWriter(f,fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    print(json.dumps(summaries,indent=2))


if __name__ == '__main__':
    main()
