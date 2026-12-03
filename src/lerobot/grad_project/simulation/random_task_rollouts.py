"""Paired random-layout Task1/2 diagnostics, using the frozen calibrated simulator.

No physical robot, task controller, snapping, or outcome-based layout selection.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from lerobot.grad_project.simulation.environment import SO101Environment

ROOT = Path('/home/eslab/lerobot')
BASE = ROOT / 'var/sim/joint_wrist_bundle_fixedmasks_20261113'
OUT = ROOT / 'var/sim/random_tasks_20261115'
COLORS = ['red', 'yellow', 'wood', 'green', 'blue']
GOAL = np.array([.26963528778157825, -.005268642601784295])


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


class Env(SO101Environment):
    def __init__(self):
        super().__init__(BASE / 'ep353/scene.xml', json.loads((BASE / 'ep353/config.json').read_text()))
        self.profile = json.loads((BASE / 'wrist_response.json').read_text())
        y, x = np.mgrid[:480, :640]
        x, y = (x - 320) / 320, (y - 240) / 240
        features = np.stack([np.ones_like(x), x, y, x*x, x*y, y*y], -1)
        self.gain = np.clip(np.exp(features @ np.array(self.profile['gain_log_polynomial_RGB'])),
                            *self.profile['gain_clip'])
        self.lut = np.array(self.profile['RGB_LUT'])

    def image(self, camera):
        im = super().image(camera)
        if camera == 'wrist':
            a = np.clip(im * self.gain, 0, 255).astype('uint8')
            out = np.stack([self.lut[a[:, :, ch], ch] for ch in range(3)], -1)
            im = np.clip(cv2.GaussianBlur(out.astype('float32'), (0, 0),
                                         self.profile['blur_sigma_px']), 0, 255).astype('uint8')
        return im


def prepare():
    from scipy.optimize import least_squares
    from lerobot.grad_project.simulation.live_policy import PROMPTS, model_path

    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'cases.json').exists(), 'Do not overwrite a frozen layout manifest'
    rng = np.random.default_rng(20261115)
    state = next(c['state'] for c in json.loads((BASE / 'cases.json').read_text())
                 if c['episode'] == 353 and c['stage'] == 'initial')
    e = Env()
    camera = e.id('camera', 'top')
    pad_ids = [e.id('geom', n) for n in ['fixed_pad', 'moving_pad']]
    lower, upper = e.model.jnt_range[e.joint_ids[:5]].T
    cases, images = [], []

    def visible(position, yaw):
        co, si = np.cos(yaw), np.sin(yaw)
        corners = np.array([[a, b, z] for a in [-.02, .02] for b in [-.02, .02] for z in [-.01, .01]])
        corners[:, :2] = corners[:, :2] @ np.array([[co, si], [-si, co]])
        points = (corners + position - e.data.cam_xpos[camera]) @ e.data.cam_xmat[camera].reshape(3, 3)
        focal = 240 / np.tan(np.deg2rad(e.model.cam_fovy[camera]) / 2)
        uv = np.c_[320 + focal * points[:, 0] / -points[:, 2],
                   240 - focal * points[:, 1] / -points[:, 2]]
        return bool(np.all(points[:, 2] < 0) and np.all(uv > [12, 12]) and np.all(uv < [628, 468]))

    def ik(position):
        # Position-only reach screen for a pad-center proxy; not a grasp/collision guarantee.
        target = np.array([*position[:2], .020])
        def error(q):
            e.data.qpos[e.qpos_ids[:5]] = q
            e.data.qpos[e.qpos_ids[5]] = e.units.to_sim([0, 0, 0, 0, 0, 24])[5]
            e.mj.mj_forward(e.model, e.data)
            return e.data.geom_xpos[pad_ids].mean(0) - target
        best = None
        for start in [np.array([0, -.8, 1., 1., 0.]), (lower + upper) / 2]:
            fit = least_squares(error, np.clip(start, lower + 1e-5, upper - 1e-5),
                                bounds=(lower, upper), max_nfev=160)
            mm = float(np.linalg.norm(error(fit.x)) * 1000)
            if best is None or mm < best['residual_mm']:
                best = {'residual_mm': mm, 'sim_joint_radians': fit.x.tolist()}
            if mm < 2:
                break
        return best

    try:
        for number in range(1, 11):
            blocks, reach = {}, {}
            for color in COLORS:
                for attempt in range(10000):
                    position = np.array([rng.uniform(.095, .33), rng.uniform(-.22, .22), .0101])
                    yaw = float(rng.uniform(-np.pi / 2, np.pi / 2))
                    if np.linalg.norm(position[:2] - [0, -.005]) > .335:
                        continue
                    if abs(position[0] - GOAL[0]) < .10 and abs(position[1] - GOAL[1]) < .15:
                        continue  # Goal + border + rotated-block clearance.
                    if any(np.linalg.norm(position[:2] - np.array(b['position'][:2])) < .075 for b in blocks.values()):
                        continue
                    e.reset(state)
                    if not visible(position, yaw):
                        continue
                    check = ik(position)
                    if check['residual_mm'] > 2:
                        continue
                    blocks[color] = {'position': position.tolist(), 'yaw_rad': yaw}
                    reach[color] = check
                    break
                else:
                    raise RuntimeError('Could not sample a valid layout')
            e.reset(state, blocks)
            # No arm/block penetration initially. All corners were projected into Top.
            for contact in e.data.contact[:e.data.ncon]:
                names = [e.mj.mj_id2name(e.model, e.mj.mjtObj.mjOBJ_GEOM, int(g)) or ''
                         for g in [contact.geom1, contact.geom2]]
                if any(n.startswith('block_') for n in names):
                    assert contact.dist > -.001, (number, names, contact.dist)
            top, wrist = e.image('top'), e.image('wrist')
            cv2.imwrite(str(OUT / f'layout{number:02d}_initial.jpg'), cv2.cvtColor(np.hstack([top, wrist]), cv2.COLOR_RGB2BGR))
            small = cv2.resize(top, (320, 240))
            cv2.putText(small, f'Layout {number:02d}', (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 100, 40), 2)
            images.append(small)
            cases.append({'layout': number, 'state': state, 'blocks': blocks, 'position_only_ik': reach})
        save(OUT / 'cases.json', cases)
        cv2.imwrite(str(OUT / 'layouts.jpg'), cv2.cvtColor(np.vstack([np.hstack(images[i:i+5]) for i in [0, 5]]), cv2.COLOR_RGB2BGR))
        files = [BASE / 'ep353/scene.xml', BASE / 'ep353/config.json', BASE / 'wrist_response.json', Path(__file__),
                 ROOT / 'src/lerobot/grad_project/simulation/async_policy.py',
                 ROOT / 'src/lerobot/grad_project/simulation/live_policy.py']
        save(OUT / 'protocol.json', {'model': str(model_path('865')), 'prompts': PROMPTS,
             'layout_seed': 20261115, 'policy_noise_seed': 1030, 'seconds': 90, 'control_hz': 30,
             'video_hz': 10, 'chunk': 50, 'remaining_threshold': .2, 'latency_ms_assumed': 120,
             'queue': 'latest_only', 'gripper_block_friction': .5, 'calibration': str(BASE),
             'reach_screen': 'Conservative radius <=335mm; pad-center position IK <=2mm within joint limits. Not collision-free path validation.',
             'initial_visibility': 'All 8 block corners project inside Top with 12px margin; occlusion not excluded.',
             'task1_slots': 'Not scored: prior color slot coordinates are not independently calibrated.',
             'evaluation': '90-second simulation diagnostic, not official 180/300-second physical evaluation.',
             'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
             'cases_sha256': hashlib.sha256((OUT / 'cases.json').read_bytes()).hexdigest()})
    finally:
        e.close()
    print('PREPARED', len(cases), flush=True)


def sample(e, step, command):
    touching = {c: set() for c in COLORS}
    table = {c: False for c in COLORS}
    pairs = set()
    for contact in e.data.contact[:e.data.ncon]:
        if contact.dist > .0005:
            continue
        names = [e.mj.mj_id2name(e.model, e.mj.mjtObj.mjOBJ_GEOM, int(g)) or '' for g in [contact.geom1, contact.geom2]]
        colors = [c for c in COLORS if 'block_' + c + '_geom' in names]
        if len(colors) == 2:
            pairs.add(tuple(sorted(colors)))
        for c in colors:
            for name in names:
                if name.startswith('fixed_pad'):
                    touching[c].add('fixed')
                if name.startswith('moving_pad'):
                    touching[c].add('moving')
                if name.startswith('table_collision'):
                    table[c] = True
    blocks = e.block_positions()
    inside = {}
    for c in COLORS:
        gid = e.id('geom', 'block_' + c + '_geom')
        rotation = e.data.geom_xmat[gid].reshape(3, 3)
        extent = np.abs(rotation) @ e.model.geom_size[gid]
        inside[c] = bool(np.all(np.abs(blocks[c][:2] - GOAL) + extent[:2] <= [.05, .10]))
    tower = 0
    if inside['red'] and table['red'] and not touching['red']:
        tower = 1
        for below, above in zip(COLORS, COLORS[1:]):
            delta = blocks[above] - blocks[below]
            if (tuple(sorted([below, above])) in pairs and not touching[above]
                    and np.linalg.norm(delta[:2]) < .025 and .012 < delta[2] < .028):
                tower += 1
            else:
                break
    return {'step': step, 'time_s': (step + 1)/30, 'state': e.state().tolist(),
            'command': np.asarray(command).tolist(), 'blocks': {c: blocks[c].tolist() for c in COLORS},
            'bilateral': {c: len(touching[c]) == 2 for c in COLORS},
            'touching': {c: bool(touching[c]) for c in COLORS}, 'table': table,
            'fully_inside': inside, 'ordered_supported_tower': tower}


def metrics(trace):
    result = {'lift_s': {}, 'stable_table_place_s': {}}
    for c in COLORS:
        lift_count = place_count = 0
        lifted = placed = None
        for i, row in enumerate(trace):
            lift_count = lift_count + 1 if row['bilateral'][c] and row['blocks'][c][2] > .035 else 0
            if lifted is None and lift_count >= 10:
                lifted = (i - 8)/30
            motion = np.linalg.norm(np.array(row['blocks'][c]) - trace[max(0, i-1)]['blocks'][c])
            good = row['table'][c] and row['fully_inside'][c] and not row['touching'][c] and motion < .0005
            place_count = place_count + 1 if good and lifted is not None else 0
            if placed is None and place_count >= 150:
                segment = np.array([r['blocks'][c] for r in trace[i-149:i+1]])
                if np.max(np.ptp(segment, axis=0)) < .003:
                    placed = (i-148)/30
        result['lift_s'][c], result['stable_table_place_s'][c] = lifted, placed
    best_tower, best_separate = 0, 0
    tower_counts = [0]*6
    for i, row in enumerate(trace):
        for n in range(1, 6):
            tower_counts[n] = tower_counts[n]+1 if row['ordered_supported_tower'] >= n else 0
            if n > best_tower and tower_counts[n] >= 150:
                segment = np.array([[r['blocks'][c] for c in COLORS[:n]] for r in trace[i-149:i+1]])
                if np.max(np.ptp(segment, axis=0)) < .003:
                    best_tower = n
        if i >= 149 and i % 15 == 14:
            segment = trace[i-149:i+1]
            count = 0
            for c in COLORS:
                if all(r['fully_inside'][c] and r['table'][c] and not r['touching'][c] for r in segment):
                    if np.max(np.ptp(np.array([r['blocks'][c] for r in segment]), axis=0)) < .003:
                        count += 1
            best_separate = max(best_separate, count)
    result.update(lifted_colors=sum(v is not None for v in result['lift_s'].values()),
                  best_stable_separate_count=best_separate, best_stable_ordered_tower=best_tower,
                  final_positions=trace[-1]['blocks'])
    return result


def run_worker(worker):
    import torch
    from lerobot.grad_project.simulation.live_policy import NativePredictor, model_path
    from lerobot.grad_project.simulation.async_policy import AsyncLiveRollout, OfflinePolicyWorker
    torch.set_num_threads(4)
    predict = NativePredictor({'parent': str(model_path('865')), 'processor': str(model_path('865'))}, seed=1030)
    for case in json.loads((OUT / 'cases.json').read_text())[worker::2]:
        for task in [1, 2]:
            stem = f'layout{case["layout"]:02d}_task{task}'
            if (OUT / (stem + '_result.json')).exists():
                continue
            print('START', stem, flush=True)
            e = Env()
            e.reset(case['state'], case['blocks'])
            requests, trace = [], []

            class Capture:
                def reset(self):
                    predict.reset()

                def __call__(self, obs):
                    chunk = predict(obs)[:, :6]
                    requests.append({'step': e.elapsed_steps, 'state': obs['observation.state'].tolist(),
                                     'task': obs['task'], 'chunk': chunk.tolist(),
                                     'image_hashes': {k: hashlib.sha256(obs[k].tobytes()).hexdigest()
                                                      for k in ['observation.images.top', 'observation.images.wrist']}})
                    return chunk

            run = AsyncLiveRollout(e, OfflinePolicyWorker(Capture()), task=task, seconds=90,
                                   threshold=.2, latency_ms=120)
            run.last_command = np.array(case['state'])
            run.playing = True
            writer = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                                       '-s', '1280x480', '-r', '10', '-i', '-', '-c:v', 'libx264',
                                       '-threads', '2', '-preset', 'veryfast', '-crf', '21', '-pix_fmt', 'yuv420p',
                                       '-movflags', '+faststart', str(OUT / (stem + '.mp4'))], stdin=subprocess.PIPE)
            try:
                for step in range(2700):
                    run.tick()
                    assert run.steps == step+1, run.status
                    trace.append(sample(e, step, run.last_command))
                    if step % 3 == 0:
                        writer.stdin.write(np.hstack([e.image('top'), e.image('wrist')]).tobytes())
                    if step in [899, 1799, 2699]:
                        print('PROGRESS', stem, (step+1)/30, flush=True)
                final = np.hstack([e.image('top'), e.image('wrist')])
                cv2.imwrite(str(OUT / (stem + '_final.jpg')), cv2.cvtColor(final, cv2.COLOR_RGB2BGR))
            finally:
                writer.stdin.close()
                status = writer.wait()
                e.close()
            assert status == 0
            save(OUT / (stem + '_trace.json'), trace)
            save(OUT / (stem + '_requests.json'), requests)
            save(OUT / (stem + '_events.json'), run.events)
            result = {'layout': case['layout'], 'task': task, 'seconds': 90, 'seed': 1030,
                      'requests': len(requests), **metrics(trace)}
            save(OUT / (stem + '_result.json'), result)
            print('RESULT', json.dumps(result), flush=True)
    print('DONE', worker, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--worker', type=int, choices=[0, 1])
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.worker is not None:
        run_worker(args.worker)
    else:
        parser.error('Choose --prepare or --worker')
