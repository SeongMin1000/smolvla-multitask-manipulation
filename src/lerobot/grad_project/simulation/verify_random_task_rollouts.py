"""Verify paired conditions, complete media and saved measurements after all20 runs."""
import csv
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from lerobot.grad_project.simulation.random_task_rollouts import OUT, COLORS, metrics, save


def verify_video(path):
    stream = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=width,height,nb_frames,duration', '-of', 'json', str(path)]))['streams'][0]
    assert int(stream['nb_frames']) == 900 and abs(float(stream['duration'])-90) < .01, (path, stream)
    assert (stream['width'], stream['height']) == (1280, 480), (path, stream)
    subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-i', str(path), '-f', 'null', '-'], check=True)
    return {'video': path.name, **stream}


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text())
    assert hashlib.sha256((OUT / 'cases.json').read_bytes()).hexdigest() == protocol['cases_sha256']
    for name, sha in protocol['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == sha, name
    rows, videos = [], []
    for case in json.loads((OUT / 'cases.json').read_text()):
        pair = []
        for task in [1, 2]:
            stem = f'layout{case["layout"]:02d}_task{task}'
            result = json.loads((OUT / (stem + '_result.json')).read_text())
            trace = json.loads((OUT / (stem + '_trace.json')).read_text())
            reqs = json.loads((OUT / (stem + '_requests.json')).read_text())
            assert len(trace) == 2700 and trace[-1]['time_s'] == 90
            assert [r['step'] for r in trace] == list(range(2700))
            assert np.isfinite(np.array([r['state'] + r['command'] for r in trace])).all()
            for request in reqs:
                assert request['task'] == protocol['prompts'][task-1]
                chunk = np.array(request['chunk'])
                assert chunk.shape == (50, 6) and np.isfinite(chunk).all()
            computed = metrics(trace)
            for key, value in computed.items():
                assert result[key] == value, (stem, key)
            pair.append(reqs[0])
            rows.append(result)
            videos.append(OUT / (stem + '.mp4'))
        assert pair[0]['image_hashes'] == pair[1]['image_hashes'], case['layout']
        np.testing.assert_array_equal(pair[0]['state'], pair[1]['state'])
        np.testing.assert_allclose(pair[0]['state'], case['state'], atol=1e-5)
    with ThreadPoolExecutor(max_workers=2) as pool:
        checks = list(pool.map(verify_video, videos))
    save(OUT / 'results.json', rows)
    summary = {}
    for task in [1, 2]:
        selected = [r for r in rows if r['task'] == task]
        summary[f'task{task}'] = {
            'runs': len(selected),
            'lifted_counts': [r['lifted_colors'] for r in selected],
            'all_five_colors_lifted_runs': sum(r['lifted_colors'] == 5 for r in selected),
            'per_color_lift_runs': {c: sum(r['lift_s'][c] is not None for r in selected) for c in COLORS},
            'best_stable_separate_counts': [r['best_stable_separate_count'] for r in selected],
            'best_stable_ordered_towers': [r['best_stable_ordered_tower'] for r in selected],
            'five_separate_runs': sum(r['best_stable_separate_count'] == 5 for r in selected),
            'five_ordered_tower_runs': sum(r['best_stable_ordered_tower'] == 5 for r in selected),
        }
    save(OUT / 'summary.json', summary)
    save(OUT / 'verification.json', {'same_initial_images_and_states_per_pair': True,
         'frozen_manifest_and_source_hashes': True, 'trace_ticks_per_run': 2700,
         'metric_recalculation_equal': True, 'full_video_decode': checks})
    with (OUT / 'results.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['layout', 'task', 'seconds', 'lifted_colors', 'stable_separate', 'stable_ordered_tower', *[c+'_lift_s' for c in COLORS]])
        for r in rows:
            writer.writerow([r['layout'], r['task'], r['seconds'], r['lifted_colors'], r['best_stable_separate_count'], r['best_stable_ordered_tower'], *[r['lift_s'][c] for c in COLORS]])
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
