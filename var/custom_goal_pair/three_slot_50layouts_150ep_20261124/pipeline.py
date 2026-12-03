from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import subprocess
import sys
import threading
import time
import shutil

import h5py
from lerobot.grad_project.simulation.three_slot_experiment import SLOTS, layouts, report

root = Path(__file__).resolve().parent
original = root.parent / 'three_slot_25layouts_75ep_20261123/train'
raw = root / 'train'
storage = Path('/mnt/sda1/lerobot_experiments') / root.name
model = root / 'model'
repo_id = 'local/panda_three_slots_150ep'
module = 'lerobot.grad_project.simulation.three_slot_experiment'


def stage(name):
    tmp = root / 'stage.tmp'
    tmp.write_text(name + '\n')
    tmp.replace(root / 'stage.txt')
    print(name, flush=True)


def collect(i):
    filename = f'layout_{i:05d}.h5'
    path = (original if i < 25 else storage) / filename
    rejected = storage / f'rejected_{i:05d}.json'
    if rejected.exists():
        return []
    if not path.is_file():
        if i < 25:
            raise FileNotFoundError(path)
        with TemporaryDirectory(dir=storage) as tmp:
            job = Path(tmp) / 'collect'
            with (root / f'collect_{i:05d}.log').open('a') as log:
                result = subprocess.run([sys.executable, '-m', module, 'collect', '--offset', str(i),
                                         '--image-compression', 'gzip', '--output', str(job)], stdout=log, stderr=subprocess.STDOUT)
            if (job / 'failed_triplet.json').is_file():
                (job / 'failed_triplet.json').replace(rejected)
                print('Rejected layout', i, flush=True)
                return []
            result.check_returncode()
            (job / filename).rename(path)
    layout = asdict(next(layouts('train', 1, i))[1])
    with h5py.File(path) as f:
        assert f.attrs['layout_id'] == i and f.attrs['split'] == 'train'
        assert f.attrs['image_size'] == 512 and f.attrs['fps'] == 20
        assert json.loads(f.attrs['layout']) == json.loads(json.dumps(layout))
        rows = [json.loads(f[task].attrs['record']) for task in SLOTS]
        assert len({(r['prefix_sha256'], r['branch_frame']) for r in rows}) == 1
        for r, task in zip(rows, SLOTS, strict=True):
            assert r['success'] and r['lifted'] and r['placed'] and r['returned']
            assert r['actual_slot'] == task and r['steps'] == 358 and r['branch_xy_error_mm'] < 8
            r.update(layout_id=i, split='train', **layout)
    link = raw / filename
    if not link.exists():
        link.symlink_to(path)
    assert link.resolve() == path
    print('Accepted layout', i, flush=True)
    return rows


def main():
    # The source files on the project disk are linked, never copied. Keep a
    # reserve even if another process consumes space during this job.
    def monitor_space():
        while True:
            for disk, reserve in [(root, 10), (storage.parent, 5)]:
                if shutil.disk_usage(disk).free < reserve * 1024 ** 3:
                    stage(f'stopped: free space below {reserve} GiB on {disk}')
                    os._exit(73)
            time.sleep(3)
    threading.Thread(target=monitor_space, daemon=True).start()
    raw.mkdir(exist_ok=True)
    storage.mkdir(exist_ok=True)
    dataset = root / 'lerobot'
    if not dataset.is_dir():
        stage('collect')
        rows = [r for i in range(25) for r in collect(i)]
        i = 25
        with ThreadPoolExecutor(max_workers=4) as pool:
            while len(rows) < 150:
                missing = (150 - len(rows)) // 3
                for group in pool.map(collect, range(i, i + missing)):
                    rows.extend(group)
                i += missing
        assert len(rows) == 150 and len({r['center'] for r in rows}) == 50
        report(raw, rows)
        stage('export')
        with (root / 'export.log').open('a') as log:
            subprocess.run([sys.executable, '-m', module, 'export', '--source', str(raw),
                            '--output', str(dataset), '--repo-id', repo_id],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    if not (root / 'verification.json').exists():
        stage('verify')
        with (root / 'verify.log').open('a') as log:
            subprocess.run([sys.executable, str(root / 'verify.py'), str(root), '150'],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    if not (model / 'complete.json').is_file():
        stage('train')
        cmd = [sys.executable, '-m', 'lerobot.grad_project.training.train_three_slot_off',
               '--dataset-root', str(dataset), '--repo-id', repo_id, '--run', str(model)]
        if model.exists():
            cmd.append('--resume')
        with (root / 'train.log').open('a') as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True,
                           env={**os.environ, 'MUJOCO_GL':'egl', 'PYOPENGL_PLATFORM':'egl'})
    stage('complete')


if __name__ == '__main__':
    main()
