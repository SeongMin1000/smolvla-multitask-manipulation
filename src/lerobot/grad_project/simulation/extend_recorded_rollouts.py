"""Extend the frozen November14 diagnostic runs; no physical robot connection.

Reconstruct the 35s integration/queue history from saved policy chunks. Verify
native states and block positions against every saved tick; advance the same CPU
noise generator once per cached request, then continue fresh policy inference.
"""
import argparse
import hashlib
import json
import runpy
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path('/home/eslab/lerobot')
OUT = ROOT / 'var/sim/extended90_20261114'
EXP = ROOT / 'var/sim/expanded_scenes_20261114'
OLD = ROOT / 'var/sim/cumulative_bundle_20261114'
BASE = ROOT / 'var/sim/joint_wrist_bundle_fixedmasks_20261113'
EPISODES = [353, 372, 365, 389, 411, 435, 459, 483, 507, 531]


def save(path, value):
    path.write_text(json.dumps(value, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=int, choices=[0, 1], required=True)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    # Exact helper snapshot used in the preceding35s runs. No rollout side effects.
    lib = runpy.run_path(str(EXP / 'scripts/common.py'))
    Env, sample, contacts, metrics = [lib[k] for k in ['Env', 'sample', 'colour_contacts', 'metrics']]
    NativePredictor, model_path, Async, Worker = [lib[k] for k in ['NativePredictor', 'model_path', 'AsyncLiveRollout', 'OfflinePolicyWorker']]
    cases = {c['episode']: c for c in json.loads((EXP / 'cases.json').read_text())}
    cases.update({c['episode']: c for c in json.loads((BASE / 'cases.json').read_text()) if c['stage'] == 'initial'})
    predict = NativePredictor({'parent': str(model_path('865')), 'processor': str(model_path('865'))})
    results = []
    for ep in EPISODES[args.worker::2]:
        for mode in ['current', 'cumulative']:
            stem = f'ep{ep}_initial_{mode}_s1030'
            old_dir = OLD if ep in [353, 372] else EXP
            old_requests = json.loads((old_dir / (stem + '_requests.json')).read_text())
            old_trace = json.loads((old_dir / (stem + '_trace.json')).read_text())
            cfg_dir = (BASE if mode == 'current' else OLD) / f'ep{ep if ep in [353, 372] else 353}'
            e = Env(cfg_dir / 'scene.xml', json.loads((cfg_dir / 'config.json').read_text()))
            case = cases[ep]
            e.reset(case['state'], case['blocks'])
            initial = sample(e, -1, case['state'])
            predict.seed = 1030
            predict.reset()
            requests = []

            class Capture:
                def reset(self):
                    predict.reset()

                def __call__(self, obs):
                    index = len(requests)
                    if index < len(old_requests):
                        saved = old_requests[index]
                        assert e.elapsed_steps == saved['step'], (stem, index, e.elapsed_steps, saved['step'])
                        np.testing.assert_array_equal(obs['observation.state'], saved['state'])
                        for key, expected in saved.get('image_hashes', {}).items():
                            assert hashlib.sha256(obs[key].tobytes()).hexdigest() == expected
                        # NativePredictor samples this exact CPU tensor once per request.
                        torch.randn(1, 50, 32, generator=predict.generator)
                        chunk = np.asarray(saved['chunk'])
                        cached = True
                    else:
                        assert e.elapsed_steps >= 1050
                        chunk = predict(obs)[:, :6]
                        cached = False
                    requests.append({'step': e.elapsed_steps, 'state': obs['observation.state'].tolist(),
                                     'chunk': chunk.tolist(), 'cached_prefix': cached})
                    return chunk

            run = Async(e, Worker(Capture()), task=2, seconds=90, threshold=.2, latency_ms=120)
            run.last_command = np.array(case['state'])
            run.playing = True
            trace = []
            suffix = OUT / (stem + '_suffix.mp4')
            writer = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                                       '-s', '1280x480', '-r', '10', '-i', '-', '-c:v', 'libx264',
                                       '-preset', 'veryfast', '-crf', '21', '-pix_fmt', 'yuv420p',
                                       '-movflags', '+faststart', str(suffix)], stdin=subprocess.PIPE)
            max_state = max_blocks = 0.
            print('START', stem, flush=True)
            try:
                for step in range(2700):
                    run.tick()
                    assert run.steps == step + 1, run.status
                    rec = sample(e, step, run.last_command)
                    for color in ['yellow', 'wood', 'green', 'blue']:
                        rec[color + '_bilateral'] = contacts(e, color)[0]
                    trace.append(rec)
                    if step < 1050:
                        prior = old_trace[step]
                        ds = float(np.max(np.abs(np.array(rec['state']) - prior['state'])))
                        db = max(float(np.max(np.abs(np.array(rec['blocks'][c]) - prior['blocks'][c]))) for c in prior['blocks'])
                        max_state = max(max_state, ds)
                        max_blocks = max(max_blocks, db)
                        assert ds <= 1e-5 and db <= 1e-8, (stem, step, ds, db)
                        np.testing.assert_array_equal(rec['command'], prior['command'])
                        if step == 1049:
                            assert len(requests) == len(old_requests)
                            print('PREFIX_VERIFIED', stem, max_state, max_blocks, flush=True)
                    elif step % 3 == 0:
                        writer.stdin.write(np.hstack([e.image('top'), e.image('wrist')]).tobytes())
                    if step in [1799, 2699]:
                        print('PROGRESS', stem, (step + 1) / 30, flush=True)
                writer.stdin.close()
                assert writer.wait() == 0
            finally:
                if writer.poll() is None:
                    writer.stdin.close()
                    writer.wait()
                e.close()
            # Lossless stream concatenation: original350frames + fresh550frames.
            concat = OUT / (stem + '_concat.txt')
            concat.write_text(f"file '{old_dir / (stem + '.mp4')}'\nfile '{suffix}'\n")
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', str(concat),
                            '-map', '0:v:0', '-c', 'copy', '-movflags', '+faststart', str(OUT / (stem + '.mp4'))], check=True)
            save(OUT / (stem + '_trace.json'), trace)
            save(OUT / (stem + '_requests.json'), requests)
            save(OUT / (stem + '_events.json'), run.events)
            res = {'episode': ep, 'kind': 'model', 'condition': mode, 'seed': 1030, 'seconds': 90,
                   'prefix_max_state_error': max_state, 'prefix_max_block_error_m': max_blocks,
                   'metrics_35s': metrics(trace[:1050], initial, 'initial'), **metrics(trace, initial, 'initial')}
            for color in ['red', 'yellow', 'wood', 'green', 'blue']:
                flags = [r[color + '_bilateral'] and r['blocks'][color][2] > .035 for r in trace]
                idx = lib['sustained'](flags, 10)
                res[color + '_lift_anytime_s'] = None if idx is None else (idx + 1) / 30
            results.append(res)
            save(OUT / f'results_worker{args.worker}.json', results)
            print('RESULT', json.dumps(res), flush=True)
    print('DONE', args.worker, flush=True)


if __name__ == '__main__':
    main()
