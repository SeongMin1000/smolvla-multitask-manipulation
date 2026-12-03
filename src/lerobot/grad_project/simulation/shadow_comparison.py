"""Isolated lighting candidates at recorded poses; no policy or physical changes."""
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from lerobot.grad_project.simulation.environment import SO101Environment

ROOT = Path('/home/eslab/lerobot')
BASE = ROOT / 'var/sim/joint_wrist_bundle_fixedmasks_20261113'
OUT = ROOT / 'var/sim/shadow_comparison_20261115'
SETTINGS = {
    'current': None,
    'shadow_only': {'ambient': .65, 'head_diffuse': .25, 'diffuse': .10, 'directions': [[0, 0, -1]]},
    'soft': {'ambient': .55, 'head_diffuse': .15, 'diffuse': .08, 'unshadowed_diffuse': .22,
             'accumulation_passes': 8,
             'directions': [[.20, .15, -1], [.02, .15, -1], [.38, .15, -1], [.20, -.03, -1], [.20, .33, -1]]},
    'relief': {'ambient': .40, 'head_diffuse': .10, 'diffuse': .10, 'unshadowed_diffuse': .40,
               'accumulation_passes': 8,
               'directions': [[.20, .15, -1], [.02, .15, -1], [.38, .15, -1], [.20, -.03, -1], [.20, .33, -1]]},
}


def image(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def save_image(path, array):
    assert cv2.imwrite(str(path), cv2.cvtColor(array, cv2.COLOR_RGB2BGR))


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    profile = json.loads((BASE / 'wrist_response.json').read_text())
    y, x = np.mgrid[:480, :640]
    x, y = (x-320)/320, (y-240)/240
    basis = np.stack([np.ones_like(x), x, y, x*x, x*y, y*y], -1)
    gain = np.clip(np.exp(basis @ np.array(profile['gain_log_polynomial_RGB'])), *profile['gain_clip'])
    lut = np.array(profile['RGB_LUT'])

    def response(im):
        a = np.clip(im*gain, 0, 255).astype('uint8')
        out = np.stack([lut[a[:, :, c], c] for c in range(3)], -1)
        return np.clip(cv2.GaussianBlur(out.astype('float32'), (0, 0), profile['blur_sigma_px']), 0, 255).astype('uint8')

    cases = json.loads((BASE / 'cases.json').read_text())
    measurements, invariant_checks = [], []
    for episode in [353, 372]:
        cfg = json.loads((BASE / f'ep{episode}/config.json').read_text())
        envs = {}
        for mode, settings in SETTINGS.items():
            folder = OUT / mode / f'ep{episode}'
            folder.mkdir(parents=True)
            tree = ET.parse(BASE / f'ep{episode}/scene.xml')
            if settings:
                visual = tree.find('visual')
                head = visual.find('headlight')
                head.set('ambient', ' '.join([str(settings['ambient'])]*3))
                head.set('diffuse', ' '.join([str(settings['head_diffuse'])]*3))
                quality = visual.find('quality')
                if quality is None:
                    quality = ET.SubElement(visual, 'quality')
                quality.set('shadowsize', '2048')
                world = tree.find('worldbody')
                for light in list(world.findall('light')):
                    world.remove(light)
                if settings.get('unshadowed_diffuse'):
                    ET.SubElement(world, 'light', name='diffuse_fill', pos='0.2 -0.2 1.4',
                                  dir='.2 .15 -1', directional='true', castshadow='false', ambient='0 0 0',
                                  specular='0 0 0', diffuse=' '.join([str(settings['unshadowed_diffuse'])]*3))
                for i, direction in enumerate(settings['directions']):
                    strength = settings['diffuse']/len(settings['directions'])
                    ET.SubElement(world, 'light', name=f'ceiling_{i}', pos='0.2 -0.2 1.4',
                                  dir=' '.join(map(str, direction)), directional='true', castshadow='true',
                                  ambient='0 0 0', specular='0 0 0', diffuse=' '.join([str(strength)]*3))
            tree.write(folder / 'scene.xml', encoding='unicode')
            (folder / 'config.json').write_text(json.dumps(cfg, indent=2))
            envs[mode] = SO101Environment(folder / 'scene.xml', cfg)
        baseline = envs['current']
        for mode, env in envs.items():
            for field in ['body_pos', 'body_quat', 'geom_pos', 'geom_quat', 'geom_size', 'geom_rgba',
                          'mat_rgba', 'jnt_range', 'actuator_gainprm', 'actuator_biasprm',
                          'actuator_forcerange', 'pair_friction', 'cam_pos', 'cam_quat', 'cam_fovy']:
                np.testing.assert_array_equal(getattr(env.model, field), getattr(baseline.model, field))
            invariant_checks.append({'episode': episode, 'mode': mode, 'geometry_material_camera_physics_equal': True})
        try:
            for case in [c for c in cases if c['episode'] == episode]:
                prefix = f'ep{episode}_f{case["frame"]}'
                for camera in ['top', 'wrist']:
                    real = image(BASE / f'{prefix}_real_{camera}.png')
                    save_image(OUT / f'{prefix}_real_{camera}.png', real)
                    views = {}
                    for mode, env in envs.items():
                        env.reset(case['state'], case['blocks'])
                        settings = SETTINGS[mode] or {}
                        passes = settings.get('accumulation_passes', 1)
                        if passes == 1:
                            im = env.image(camera)
                        else:
                            # Deterministic disk quadrature of a broad ceiling source.
                            # All samples use exactly the same geometry, state and camera.
                            total = np.zeros((480, 640, 3), dtype=np.float32)
                            for batch in range(passes):
                                for light in range(5):
                                    k = batch*5 + light
                                    radius = .9*np.sqrt((k+.5)/(passes*5))
                                    angle = k*2.399963229728653
                                    env.model.light_dir[light+1] = [.20+radius*np.cos(angle), .15+radius*np.sin(angle), -1]
                                env.mj.mj_forward(env.model, env.data)
                                total += env.image(camera)
                            im = np.rint(total/passes).clip(0, 255).astype('uint8')
                        if camera == 'wrist':
                            im = response(im)
                        views[mode] = im
                        save_image(OUT / f'{prefix}_{mode}_{camera}.png', im)
                    for mode, im in views.items():
                        # Fixed intersection of original white-paper masks; descriptive only.
                        hr = cv2.cvtColor(real, cv2.COLOR_RGB2HSV)
                        hb = cv2.cvtColor(views['current'], cv2.COLOR_RGB2HSV)
                        mask = (hr[:, :, 1] < 60) & (hr[:, :, 2] > 110) & (hb[:, :, 1] < 60) & (hb[:, :, 2] > 110)
                        mask[:40] = False
                        mask = cv2.erode(mask.astype('uint8'), np.ones((9, 9), np.uint8)).astype(bool)
                        measurements.append({'episode': episode, 'frame': case['frame'], 'camera': camera,
                            'mode': mode, 'paper_pixels': int(mask.sum()),
                            'paper_rgb_mae': float(np.abs(im.astype(float)-real)[mask].mean()),
                            'paper_median_rgb': np.median(im[mask], axis=0).tolist(),
                            'paper_real_median_rgb': np.median(real[mask], axis=0).tolist(),
                            'clipped_channel_fraction': float(np.mean(im >= 254))})
                    tiles = []
                    for name, im in [('REAL', real), ('CURRENT', views['current']), ('SOFT', views['soft']), ('RELIEF', views['relief'])]:
                        tile = cv2.resize(im, (480, 360))
                        cv2.rectangle(tile, (0, 0), (480, 29), (20, 26, 35), -1)
                        cv2.putText(tile, f'{name} | {episode} f{case["frame"]} {camera}', (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
                        tiles.append(tile)
                    save_image(OUT / f'{prefix}_comparison_{camera}.jpg', np.hstack(tiles))
                print('RENDERED', prefix, flush=True)
        finally:
            for env in envs.values():
                env.close()
    (OUT / 'cases.json').write_text(json.dumps(cases, indent=2))
    (OUT / 'measurements.json').write_text(json.dumps(measurements, indent=2))
    (OUT / 'protocol.json').write_text(json.dumps({'base': str(BASE), 'settings': SETTINGS,
        'fixed': 'Recorded native states, estimated block poses, camera poses/FOV, materials, wrist response, physics.',
        'soft_light_approximation': 'Weak shadow component plus unshadowed diffuse fill. Average8renders with5directional lights sampling a40direction disk. Fixed deterministic directions, unchanged state. Not a path-traced area light; XML alone gives only a5direction preview. Runtime needs this same accumulation code.',
        'evaluation': '12 recorded-pose reconstructions, 2 cameras. No model inference, success claims, or default promotion.',
        'limits': 'Real room lighting and camera ISP unmeasured. Geometry/layout mismatch remains. White-paper RGB metrics do not identify depth accuracy.',
        'invariants': invariant_checks,
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, indent=2))
    shutil.copyfile(ROOT / 'src/lerobot/grad_project/simulation/shadow_comparison.html', OUT / 'index.html')
    print('DONE', OUT, flush=True)


if __name__ == '__main__':
    main()
