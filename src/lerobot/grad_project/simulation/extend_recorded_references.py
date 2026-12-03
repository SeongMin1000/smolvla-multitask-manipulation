"""Extract only the available actual demonstration frames for the90s viewer."""
import json
import subprocess
from pathlib import Path
import pyarrow.parquet as pq

D = Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017')
P = Path('var/sim/extended90_20261114')
episodes = [353, 372, 365, 389, 411, 435, 459, 483, 507, 531]
rows = pq.read_table(D / 'meta/episodes/chunk-000/file-000.parquet', filters=[('episode_index', 'in', episodes)]).to_pylist()
provenance = []
for r in rows:
    ep = r['episode_index']
    assert 'stack each block' in ' '.join(r['tasks'])
    end = min(2701, int(r['length']))
    count = (end - 2) // 3 + 1
    for cam in ['top', 'wrist']:
        key = 'videos/observation.images.' + cam
        source = D / f'videos/observation.images.{cam}' / f"chunk-{int(r[key+'/chunk_index']):03d}" / f"file-{int(r[key+'/file_index']):03d}.mp4"
        ts = max(float(r[key + '/from_timestamp']) - 1e-6, 0)
        out = P / f'ep{ep}_real_{cam}.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{ts:.9f}', '-c:v', 'libdav1d', '-i', str(source), '-an',
                        '-vf', f"trim=start_frame=1:end_frame={end},select='not(mod(n,3))',setpts=N/(10*TB)",
                        '-frames:v', str(count), '-r', '10', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18',
                        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)], check=True)
        provenance.append({'episode': ep, 'camera': cam, 'source': str(source), 'start_timestamp': float(r[key + '/from_timestamp']),
                           'episode_length_frames': int(r['length']), 'first_frame': 1, 'exclusive_end_frame': end,
                           'display_frames': count, 'duration_s': count / 10, 'padded': False})
        (P / 'reference_provenance.json').write_text(json.dumps(provenance, indent=2))
    print('REFERENCE', ep, count / 10, flush=True)
