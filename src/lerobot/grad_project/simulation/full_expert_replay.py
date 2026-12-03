"""Full recorded-action physics replay, 10 complete demonstrations per task.

No policy, per-frame state forcing, object attachment, or success controller.
Image-derived initial layouts and Task1 endpoint references are estimates.
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import least_squares, linear_sum_assignment

from lerobot.grad_project.simulation.calibration import block_detections
from lerobot.grad_project.simulation.random_task_rollouts import BASE, COLORS, GOAL, Env, metrics, sample, save

OUT = Path('/home/eslab/lerobot/var/sim/full_expert_replay_20261116')
DATA = Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017')
EPISODES = {1: np.rint(np.linspace(0, 352, 10)).astype(int).tolist(),
            2: np.rint(np.linspace(353, 574, 10)).astype(int).tolist()}


def metadata():
    return {r['episode_index']: r for r in pq.read_table(DATA/'meta/episodes/chunk-000/file-000.parquet').to_pylist()}


def rows_for(ep):
    return sorted(pq.read_table(DATA/'data/chunk-000/file-000.parquet',
                               filters=[('episode_index', '=', ep)]).to_pylist(), key=lambda r: r['frame_index'])


def video_source(meta, camera):
    key = 'videos/observation.images.' + camera
    path = DATA / f'videos/observation.images.{camera}' / f"chunk-{int(meta[key+'/chunk_index']):03d}" / f"file-{int(meta[key+'/file_index']):03d}.mp4"
    return path, float(meta[key+'/from_timestamp'])


def frame(meta, number, camera):
    path, timestamp = video_source(meta, camera)
    buf = subprocess.check_output(['ffmpeg', '-v', 'error', '-ss', f'{timestamp+number/30:.9f}',
                                  '-threads', '1', '-c:v', 'libdav1d', '-i', str(path),
                                  '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'])
    return np.frombuffer(buf, np.uint8).reshape(480, 640, 3).copy()


def image(path, pixels):
    cv2.imwrite(str(path), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))


class LayoutFit:
    def __init__(self, env):
        cid = env.id('camera', 'top')
        self.rot = env.data.cam_xmat[cid].reshape(3, 3).copy()
        self.pos = env.data.cam_xpos[cid].copy()
        self.f = 240 / np.tan(np.deg2rad(env.model.cam_fovy[cid])/2)
        self.corners = np.array([[x, y, z] for x in [-.02, .02] for y in [-.02, .02] for z in [.0001, .0201]])

    def project(self, xyz):
        v = (np.asarray(xyz)-self.pos) @ self.rot
        return np.c_[320+self.f*v[:, 0]/-v[:, 2], 240-self.f*v[:, 1]/-v[:, 2]]

    def ray(self, uv):
        d = self.rot @ [(uv[0]-320)/self.f, -(uv[1]-240)/self.f, -1]
        return self.pos + d*(.0201-self.pos[2])/d[2]

    def box(self, params):
        x, y, angle = params
        c, s = np.cos(angle), np.sin(angle)
        points = self.corners.copy()
        points[:, :2] = points[:, :2] @ np.array([[c, s], [-s, c]]) + [x, y]
        return cv2.boxPoints(cv2.minAreaRect(self.project(points).astype('float32')))

    def fit(self, im, overrides=None):
        detections = block_detections(im, roi_y=(45, 440))
        # Dark target tape can acquire a blue hue; actual navy block is saturated.
        blue_image = im.copy()
        blue_image[cv2.cvtColor(im, cv2.COLOR_RGB2HSV)[:, :, 1] < 100] = 0
        saturated = block_detections(blue_image, roi_y=(45, 440))
        if 'blue' in saturated:
            detections['blue'] = saturated['blue']
        for color, (x0, x1, y0, y1) in (overrides or {}).items():
            masked = np.zeros_like(im)
            source = blue_image if color == 'blue' else im
            masked[y0:y1, x0:x1] = source[y0:y1, x0:x1]
            found = block_detections(masked, roi_y=(0, 480))
            if color not in found:
                raise ValueError(f'ROI missing {color}')
            detections[color] = found[color]
        blocks, quality = {}, {}
        annotated = im.copy()
        for color, detection in detections.items():
            target = np.array(detection['rect_pixels'])
            p = self.ray(detection['pixel'])
            v = self.ray(target[1])-self.ray(target[0])
            angle = np.arctan2(v[1], v[0])
            def residual(params):
                b = self.box(params)
                dist = ((b[:, None]-target[None])**2).sum(-1)
                a, bidx = linear_sum_assignment(dist)
                return (b[a]-target[bidx]).ravel()
            # Several yaw starts avoid rectangular-corner association local minima.
            candidates = [least_squares(residual, [*p[:2], angle+offset],
                          bounds=([p[0]-.03, p[1]-.03, angle-1.6], [p[0]+.03, p[1]+.03, angle+1.6]),
                          diff_step=1e-3, max_nfev=160)
                          for offset in [0, -.7, -.35, .35, .7]]
            result = min(candidates, key=lambda r: np.sum(residual(r.x)**2))
            blocks[color] = {'position': [*result.x[:2].tolist(), .0101], 'yaw_rad': float(result.x[2])}
            quality[color] = {'rectangle_error_px': float(np.sqrt(np.sum(residual(result.x)**2)/4)), 'pixel': detection['pixel']}
            cv2.polylines(annotated, [self.box(result.x).astype('int32')], True, (0, 255, 255), 1)
            cv2.putText(annotated, color, tuple(target.mean(0).astype(int)), 0, .5, (255, 0, 255), 1)
        return blocks, quality, annotated


def prepare():
    OUT.mkdir(exist_ok=True)
    assert not list(OUT.glob('*_result.json')), 'Cannot refit layouts after replay outcomes'
    protocol = {'episodes': EPISODES, 'selection': '10 evenly spaced original full episodes per task, selected before results; no placement-only additions.',
                'dataset': str(DATA), 'calibration': str(BASE/'ep353'), 'control_hz': 30,
                'replay': 'Every recorded action; reset recorded observation.state only once, before frame0. No subsequent forcing.',
                'tail': 'Hold final recorded command 5 seconds to test settling; labelled separately from recorded demonstration.',
                'task1': 'All five flat <=15deg, table-supported, no finger contact, whole footprints inside target, stable >=5s. Separate per-color endpoint check <=15mm against image-estimated actual final block centres.',
                'task2': 'Ordered red/yellow/wood/green/blue contacting tower, adjacent XY distance <25mm, Z difference12..28mm, base on table inside goal, all flat <=15deg, no finger contact, position range <3mm for5s.',
                'limitations': 'Initial block poses and Task1 references inferred from RGB with frozen approximate camera. Historical joint calibration may differ by session. Not a model or hardware success rate.',
                'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [BASE/'ep353/scene.xml', BASE/'ep353/config.json', BASE/'wrist_response.json']}}
    save(OUT/'protocol.json', protocol)
    metas = metadata()
    overrides = json.loads((OUT/'detection_overrides.json').read_text()) if (OUT/'detection_overrides.json').exists() else {}
    env = Env()
    fit = LayoutFit(env)
    cases, tiles = [], []
    for task, eps in EPISODES.items():
        for ep in eps:
            meta, rows = metas[ep], rows_for(ep)
            assert len(rows) == meta['length'] and len(rows) > 1000
            assert ('stack each block' in meta['tasks'][0]) == (task == 2)
            im = frame(meta, 0, 'top')
            image(OUT/f'ep{ep}_initial_real.png', im)
            blocks, quality, annotated = fit.fit(im, overrides.get(str(ep), {}).get('initial'))
            assert set(blocks) == set(COLORS), (ep, blocks.keys())
            env.reset(rows[0]['observation.state'], blocks)
            panel = np.hstack([annotated, env.image('top')])
            cv2.putText(panel, f'Task{task} ep{ep} INITIAL real / simulation', (10, 25), 0, .65, (255, 50, 0), 2)
            image(OUT/f'ep{ep}_initial_compare.jpg', panel)
            tiles.append(cv2.resize(panel, (640, 240)))
            last = frame(meta, len(rows)-1, 'top')
            image(OUT/f'ep{ep}_final_real.png', last)
            references, ref_quality = {}, {}
            if task == 1:
                references, ref_quality, annotation = fit.fit(last, overrides.get(str(ep), {}).get('final'))
                image(OUT/f'ep{ep}_reference_fit.jpg', annotation)
            cases.append({'episode': ep, 'task': task, 'frames': len(rows), 'seconds': len(rows)/30,
                          'state': rows[0]['observation.state'], 'blocks': blocks, 'initial_fit': quality,
                          'reference_blocks': references, 'reference_fit': ref_quality, 'task_text': meta['tasks'][0]})
            print('PREPARE', ep, task, len(rows), flush=True)
    env.close()
    save(OUT/'cases.json', cases)
    for task in [1, 2]:
        group = tiles[(task-1)*10:task*10]
        image(OUT/f'task{task}_initial_review.jpg', np.vstack([np.hstack(group[k:k+2]) for k in range(0, 10, 2)]))
    save(OUT/'source_metadata.json', [{k: v for k, v in metas[c['episode']].items() if not k.startswith('stats/')} for c in cases])


def score(trace, case):
    result = metrics(trace)
    n = len(trace)
    positions = np.array([[r['blocks'][c] for c in COLORS] for r in trace])
    # Both broad faces are equivalent for these unmarked40x40x20mm blocks.
    flat = np.array([[min(r['tilt_deg'][c], 180-r['tilt_deg'][c]) <= 15 for c in COLORS] for r in trace])
    good = np.array([[r['fully_inside'][c] and r['table'][c] and not r['touching'][c] for c in COLORS] for r in trace]) & flat
    # Stable range checks use all150samples, and require no contact with fingers.
    max_separate = max_tower = max_slots = 0
    first_full = first_slots = None
    final_good = None
    refs = case['reference_blocks']
    errors = np.full((n, 5), np.nan)
    for j, c in enumerate(COLORS):
        if c in refs:
            errors[:, j] = np.linalg.norm(positions[:, j, :2]-np.array(refs[c]['position'][:2]), axis=1)*1000
    for i in range(149, n):
        segment = slice(i-149, i+1)
        stable = np.max(np.ptp(positions[segment], axis=0), axis=1) < .003
        placed = good[segment].all(0) & stable
        slots = placed & (errors[segment] <= 15).all(0)
        tower = min(r['ordered_supported_tower'] for r in trace[i-149:i+1])
        for j in range(tower):
            if not (stable[j] and flat[segment, j].all()):
                tower = j
                break
        max_separate = max(max_separate, int(placed.sum()))
        max_slots = max(max_slots, int(slots.sum()))
        max_tower = max(max_tower, tower)
        if first_full is None and (placed.all() if case['task'] == 1 else tower == 5):
            first_full = (i+1)/30
        if first_slots is None and slots.all():
            first_slots = (i+1)/30
        final_good = {'placed': placed.tolist(), 'slots': slots.tolist(), 'tower': tower}
    result.update(best_flat_separate_count=max_separate, best_flat_ordered_tower=max_tower,
                  best_image_reference_slot_count=max_slots, full_geometry_success=first_full is not None,
                  full_success_verified_s=first_full, image_reference_slots_success=first_slots is not None,
                  final_stable=final_good, final_reference_error_mm={c: (float(errors[-1,j]) if np.isfinite(errors[-1,j]) else None) for j,c in enumerate(COLORS)},
                  final_tilt_deg=trace[-1]['tilt_deg'])
    return result


def writer(path):
    return subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                             '-s', '1280x480', '-r', '10', '-i', '-', '-an', '-c:v', 'libx264',
                             '-threads', '2', '-preset', 'veryfast', '-crf', '21', '-pix_fmt', 'yuv420p',
                             '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)


def run(episodes=None):
    cases = json.loads((OUT/'cases.json').read_text())
    metas = metadata()
    protocol = json.loads((OUT/'protocol.json').read_text())
    for p, sha in protocol['source_sha256'].items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == sha
    digest = hashlib.sha256((OUT/'cases.json').read_bytes()).hexdigest()
    for case in cases:
        ep = case['episode']
        if episodes is not None and ep not in episodes:
            continue
        if (OUT/f'ep{ep}_result.json').exists():
            continue
        start = time.monotonic()
        rows, meta = rows_for(ep), metas[ep]
        total = len(rows)+150
        # Actual reference clips show recorded frames0,3,6,..., with no fabricated tail.
        for camera in ['top', 'wrist']:
            path, ts = video_source(meta, camera)
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{ts:.9f}', '-threads', '1', '-c:v', 'libdav1d',
                            '-i', str(path), '-an', '-vf', f"trim=end_frame={len(rows)},select='not(mod(n,3))',setpts=N/(10*TB)",
                            '-frames:v', str((len(rows)+2)//3), '-r', '10', '-c:v', 'libx264', '-threads', '2',
                            '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                            str(OUT/f'ep{ep}_real_{camera}.mp4')], check=True)
        env = Env()
        env.reset(case['state'], case['blocks'])
        trace = []
        w = writer(OUT/f'ep{ep}_sim.mp4')
        try:
            for step in range(total):
                # Render state at t before applying action[t], matching real observation[t].
                if step % 3 == 0:
                    panel = np.hstack([env.image('top'), env.image('wrist')])
                    label = f'Task{case["task"]} ep{ep} {step/30:.1f}s | ' + ('recorded ACTION replay' if step < len(rows) else 'EXTRA 5s: hold last command')
                    cv2.putText(panel, label, (8, 23), 0, .55, (255, 80, 0), 2)
                    w.stdin.write(panel.tobytes())
                command = rows[min(step, len(rows)-1)]['action']
                env.step(command)
                record = sample(env, step, command)
                record['tilt_deg'] = {c: float(np.rad2deg(np.arccos(np.clip(env.data.geom_xmat[env.id('geom', 'block_'+c+'_geom')].reshape(3,3)[2,2], -1, 1)))) for c in COLORS}
                trace.append(record)
            image(OUT/f'ep{ep}_final_sim.jpg', np.hstack([env.image('top'), env.image('wrist')]))
        finally:
            w.stdin.close()
            assert w.wait() == 0
            env.close()
        save(OUT/f'ep{ep}_trace.json', trace)
        result = {'episode': ep, 'task': case['task'], 'recorded_frames': len(rows), 'recorded_seconds': len(rows)/30,
                  'total_steps': total, 'layout_sha256': digest, 'action_sha256': hashlib.sha256(np.asarray([r['action'] for r in rows], dtype=np.float32).tobytes()).hexdigest(),
                  **score(trace, case), 'wall_seconds': time.monotonic()-start}
        result['during_recording'] = score(trace[:len(rows)], case)
        save(OUT/f'ep{ep}_result.json', result)
        print('RESULT', ep, 'task', case['task'], 'lift', result['lifted_colors'], 'placed', result['best_flat_separate_count'],
              'tower', result['best_flat_ordered_tower'], 'slots', result['best_image_reference_slot_count'],
              'wall', round(result['wall_seconds'], 1), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'run'])
    parser.add_argument('--episodes', nargs='+', type=int)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare()
    else:
        run(args.episodes)
