"""Matched soft-light policy rollouts; fixed physics, latency and noise seed."""
import argparse
import fcntl
import hashlib
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from lerobot.grad_project.simulation import random_task_rollouts as baseline
from lerobot.grad_project.simulation.environment import SO101Environment

ROOT = baseline.ROOT
OUT = ROOT / 'var/sim/shadow_tasks_20261115'
REFERENCE = baseline.OUT
SCENE = ROOT / 'var/sim/shadow_comparison_20261115/soft/ep353'


class SoftEnv(SO101Environment):
    def __init__(self):
        self.image_cache = {}
        super().__init__(SCENE / 'scene.xml', json.loads((SCENE / 'config.json').read_text()))
        self.profile = json.loads((baseline.BASE / 'wrist_response.json').read_text())
        y, x = np.mgrid[:480, :640]
        x, y = (x-320)/320, (y-240)/240
        features = np.stack([np.ones_like(x), x, y, x*x, x*y, y*y], -1)
        self.gain = np.clip(np.exp(features @ np.array(self.profile['gain_log_polynomial_RGB'])),
                            *self.profile['gain_clip'])
        self.lut = np.array(self.profile['RGB_LUT'])
        k = np.arange(40)
        radius = .9*np.sqrt((k+.5)/40)
        angle = k*2.399963229728653
        self.directions = np.c_[.20+radius*np.cos(angle), .15+radius*np.sin(angle), -np.ones(40)].reshape(8, 5, 3)

    def reset(self, state=None, blocks=None):
        self.image_cache.clear()
        return super().reset(state, blocks)

    def step(self, command):
        self.image_cache.clear()
        return super().step(command)

    def image(self, camera):
        if camera in self.image_cache:
            return self.image_cache[camera].copy()
        total = np.zeros((480, 640, 3), dtype=np.float32)
        for directions in self.directions:
            self.model.light_dir[1:6] = directions
            # Update lights only: never recompute contact dynamics during rendering.
            self.mj.mj_camlight(self.model, self.data)
            total += SO101Environment.image(self, camera)
        im = np.rint(total/8).clip(0, 255).astype('uint8')
        if camera == 'wrist':
            a = np.clip(im*self.gain, 0, 255).astype('uint8')
            out = np.stack([self.lut[a[:, :, c], c] for c in range(3)], -1)
            im = np.clip(cv2.GaussianBlur(out.astype('float32'), (0, 0), self.profile['blur_sigma_px']), 0, 255).astype('uint8')
        self.image_cache[camera] = im
        return im.copy()


def prepare():
    OUT.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(REFERENCE / 'cases.json', OUT / 'cases.json')
    a, b = baseline.Env(), SoftEnv()
    checks = {}
    try:
        for field in ['body_pos','body_quat','geom_pos','geom_quat','geom_size','geom_rgba','mat_rgba',
                      'jnt_range','actuator_gainprm','actuator_biasprm','actuator_forcerange','pair_friction',
                      'cam_pos','cam_quat','cam_fovy']:
            np.testing.assert_array_equal(getattr(a.model, field), getattr(b.model, field))
        case = next(c for c in json.loads((baseline.BASE / 'cases.json').read_text())
                    if c['episode'] == 353 and c['stage'] == 'initial')
        b.reset(case['state'], case['blocks'])
        start = time.monotonic()
        for camera in ['top', 'wrist']:
            im = b.image(camera)
            path = SCENE.parent.parent / f'ep353_f{case["frame"]}_soft_{camera}.png'
            ref = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            np.testing.assert_array_equal(im, ref)
        checks['two_camera_render_seconds'] = time.monotonic()-start
        checks['static_candidate_pixel_exact'] = True
        case = json.loads((REFERENCE / 'cases.json').read_text())[0]
        a.reset(case['state'], case['blocks']); b.reset(case['state'], case['blocks'])
        trace = json.loads((REFERENCE / 'layout01_task1_trace.json').read_text())
        for row in trace[:90]:
            a.step(row['command']); b.step(row['command'])
            if row['step'] % 15 == 0:
                b.image('top'); b.image('wrist')
            np.testing.assert_array_equal(a.data.qpos, b.data.qpos)
            np.testing.assert_array_equal(a.data.qvel, b.data.qvel)
        checks['rendering_leaves_physics_bitwise_equal_90_control_steps'] = True
        checks['geometry_cameras_materials_physics_equal'] = True
    finally:
        a.close(); b.close()
    protocol = json.loads((REFERENCE / 'protocol.json').read_text())
    sources = [Path(__file__), Path(baseline.__file__), SCENE/'scene.xml', SCENE/'config.json',
               baseline.BASE/'wrist_response.json']
    protocol.update(reference=str(REFERENCE), condition='soft', checks=checks,
        change='Lighting/headlight only. Eight renders, five shadow lights each, deterministic 40-direction average before wrist response.',
        render_note='mj_camlight updates only light/camera transforms; no added dynamics. Cached only within unchanged physics step.',
        video_fps=10, simulated_latency_ms=120,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    baseline.save(OUT / 'protocol.json', protocol)
    print(json.dumps(checks), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--worker', type=int, choices=[0, 1])
    parser.add_argument('--condition', choices=['current', 'soft'], default='soft')
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.worker is not None:
        baseline.OUT = OUT / args.condition
        if args.condition == 'soft':
            baseline.Env = SoftEnv
        # Prevent overlapping restart/queued workers from overwriting a trial.
        with (OUT / f'{args.condition}_worker{args.worker}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            baseline.run_worker(args.worker)
    else:
        parser.error('Choose --prepare or --worker')
