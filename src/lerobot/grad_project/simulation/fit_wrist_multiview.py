"""Constrained, multiview wrist/kinematics image calibration experiment.

No object resizing, floating blocks, image warps, policy feedback or deployment.
Top-only block reconstruction is separate from shared camera/joint calibration.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from lerobot.grad_project.simulation.diagnose_wrist_scale import (
    BASE, ROOT, boundary_distance, finite_json, mask_rect, read, red_mask,
)
from lerobot.grad_project.simulation.environment import SO101Environment

OUT = ROOT / 'var/sim/wrist_multiview_constrained_20261115'
FIT = {(353, 0), (353, 119), (353, 311), (353, 356), (372, 0), (372, 148)}
BOUNDS = [(-4, 4)] * 5 + [(-15, 15)] * 3 + [(-8, 8)] * 3 + [(-8, 8)]


def write(name, value):
    (OUT / name).write_text(json.dumps(finite_json(value), indent=2, allow_nan=False))


def largest(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    return labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]) if n > 1 else mask


class Experiment:
    def __init__(self):
        self.cases = read(BASE / 'cases.json')
        self.ann = read(ROOT / 'var/sim/wrist_pose_fov_20261112/annotations.json')
        self.edges = read(ROOT / 'var/sim/wrist_pose_fov_20261112/multiview/summary.json')['release_visible_edge_metrics']
        self.envs, self.camera_bases, self.meshes, self.renderers = {}, {}, {}, {}
        self.items = []
        for ep in [353, 372]:
            e = SO101Environment(BASE / f'ep{ep}/scene.xml', read(BASE / f'ep{ep}/config.json'), render=False)
            e.model.vis.quality.offsamples = 0
            e.renderer = mujoco.Renderer(e.model, 480, 640)
            self.envs[ep] = e
            cid = e.id('camera', 'wrist')
            self.camera_bases[ep] = (e.model.cam_pos[cid].copy(), Rotation.from_quat(e.model.cam_quat[cid][[1, 2, 3, 0]]), float(e.model.cam_fovy[cid]))
            self.meshes[ep] = []
            for name in ['wrist_roll_follower_so101_v1', 'moving_jaw_so101_v1']:
                g = next(g for g in range(e.model.ngeom) if e.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and e.model.geom_group[g] == 2 and mujoco.mj_id2name(e.model, mujoco.mjtObj.mjOBJ_MESH, int(e.model.geom_dataid[g])) == name)
                mid = e.model.geom_dataid[g]
                vertices = e.model.mesh_vert[e.model.mesh_vertadr[mid]:e.model.mesh_vertadr[mid] + e.model.mesh_vertnum[mid]].copy()
                self.meshes[ep].append((g, vertices))
            for scale in [2, 4]:
                r = mujoco.Renderer(e.model, 480 // scale, 640 // scale)
                r.enable_segmentation_rendering()
                self.renderers[ep, scale] = r
        for case in self.cases:
            ep, f = case['episode'], case['frame']
            item = {'case': case, 'fit': (ep, f) in FIT, 'blocks': copy.deepcopy(case['blocks']), 'real': {}, 'masks': {}}
            e = self.envs[ep]
            e.reset(case['state'], case['blocks'])
            item['robotids'] = np.where(np.all(np.isclose(e.model.geom_rgba[:, :3], e.config['materials']['robot'][:3]), axis=1))[0]
            for cam in ['top', 'wrist']:
                im = cv2.cvtColor(cv2.imread(str(BASE / f'ep{ep}_f{f}_real_{cam}.png')), cv2.COLOR_BGR2RGB)
                item['real'][cam] = im
                for scale in [2, 4]:
                    sm = cv2.resize(im, (640 // scale, 480 // scale), interpolation=cv2.INTER_AREA)
                    h = cv2.cvtColor(sm, cv2.COLOR_RGB2HSV)
                    if cam == 'wrist':
                        robot = largest((h[..., 0] >= 112) & (h[..., 0] <= 146) & (h[..., 1] > 75) & (h[..., 2] > 35))
                        robot[420 // scale:] = False
                        robot[:, 400 // scale:] = False
                        red = red_mask(sm)
                    else:
                        pred = self.seg(e, 'top', scale)
                        region = cv2.dilate(np.isin(pred[..., 0], item['robotids']).astype('uint8'), np.ones((40 // scale + 1, 40 // scale + 1), np.uint8)).astype(bool)
                        robot = (h[..., 0] >= 115) & (h[..., 0] <= 151) & (h[..., 1] > 80) & (h[..., 2] > 35) & region
                        robot[:100 // scale] = False
                        center = self.project(e, [e.data.geom_xpos[e.id('geom', 'block_red_geom')]], 'top')[0] / scale
                        yy, xx = np.mgrid[:480 // scale, :640 // scale]
                        roi = (abs(xx - center[0]) < 60 / scale) & (abs(yy - center[1]) < 60 / scale)
                        red = largest(((h[..., 0] < 16) | (h[..., 0] > 166)) & (h[..., 1] > 45) & (h[..., 2] > 20) & roi)
                    item['masks'][cam, 'robot', scale] = robot
                    item['masks'][cam, 'red', scale] = red
            item['edge'] = next((a['points'] for a in self.edges if a['episode'] == ep and a['frame'] == f and a['valid']), None)
            self.items.append(item)

    def seg(self, e, camera, scale):
        ep = next(ep for ep, env in self.envs.items() if env is e)
        renderer = self.renderers[ep, scale]
        renderer.update_scene(e.data, camera=camera)
        return renderer.render()

    def camera(self, ep, x):
        p, rotation, fovy = self.camera_bases[ep]
        return p + rotation.apply(np.array(x[5:8]) / 1000), rotation * Rotation.from_rotvec(np.deg2rad(x[8:11])), fovy + x[11]

    def setup(self, item, x, original=False):
        case = item['case']
        ep = case['episode']
        e = self.envs[ep]
        cid = e.id('camera', 'wrist')
        p, r, fov = self.camera(ep, x)
        e.model.cam_pos[cid] = p
        e.model.cam_quat[cid] = r.as_quat()[[3, 0, 1, 2]]
        e.model.cam_fovy[cid] = fov
        state = np.array(case['state'], dtype=float)
        state[:5] += x[:5]
        e.reset(state, case['blocks'] if original else item['blocks'])
        return e

    @staticmethod
    def project(e, points, camera='wrist'):
        cid = e.id('camera', camera)
        v = (np.asarray(points) - e.data.cam_xpos[cid]) @ e.data.cam_xmat[cid].reshape(3, 3)
        focal = 240 / np.tan(np.deg2rad(e.model.cam_fovy[cid]) / 2)
        return np.c_[320 + focal * v[:, 0] / -v[:, 2], 240 - focal * v[:, 1] / -v[:, 2]]

    def floor_and_block(self, e, ep):
        floor, overlap = [], []
        m, d = e.model, e.data
        red = e.id('geom', 'block_red_geom')
        for g, vertices in self.meshes[ep]:
            w = vertices @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            valid = np.zeros(len(w), bool)
            for name in ['table_collision', 'table_collision_left', 'table_collision_right']:
                t = e.id('geom', name)
                valid |= np.all(abs(w[:, :2] - d.geom_xpos[t, :2]) <= m.geom_size[t, :2], axis=1)
            floor.append(float(max(-w[valid, 2].min(), 0)*1000) if valid.any() else 0.)
            local = (w - d.geom_xpos[red]) @ d.geom_xmat[red].reshape(3, 3)
            overlap.append(float(max(np.min(m.geom_size[red] - abs(local), axis=1).max(), 0)*1000))
        return max(floor), max(overlap)

    def measure(self, item, x, original=False, scale=4):
        c = item['case']
        ep = c['episode']
        e = self.setup(item, x, original)
        row = {'episode':ep, 'frame':c['frame'], 'stage':c['stage'], 'split':'fit' if item['fit'] else 'check'}
        loss = 0.
        for cam in ['top', 'wrist']:
            s = self.seg(e, cam, scale)
            ok = s[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
            masks = {'red': ok & (s[..., 0] == e.id('geom', 'block_red_geom')), 'robot': ok & (np.isin(s[..., 0], item['robotids']) if cam == 'top' else s[..., 0] == self.meshes[ep][0][0])}
            if cam == 'top':
                masks['robot'][:100 // scale] = False
            else:
                masks['robot'][420 // scale:] = False
                masks['robot'][:, 400 // scale:] = False
            for kind in ['robot'] + (['red'] if c['stage'] != 'initial' else []):
                a, b = item['masks'][cam, kind, scale], masks[kind]
                distance = boundary_distance(a, b) * scale
                iou = float((a & b).sum() / max((a | b).sum(), 1))
                row[cam+'_'+kind+'_boundary_px'] = distance
                row[cam+'_'+kind+'_iou'] = iou
                weight = {'top_robot': 1.5, 'top_red': 1.5, 'wrist_robot': 1.0, 'wrist_red': 2.0}[cam+'_'+kind]
                loss += weight * (distance / 10 + 2 * (1 - iou))
                if cam == 'wrist' and kind == 'red':
                    ra, rb = mask_rect(a) * scale, mask_rect(b) * scale
                    row['red_center_error_px'] = float(np.linalg.norm(ra[:2] - rb[:2]))
                    row['red_size_error_pct'] = float(np.mean(abs(rb[2:] / ra[2:] - 1))*100)
        uv = self.project(e, self.ann['target_world'])
        if c['stage'] == 'initial':
            row['goal_error_px'] = float(np.linalg.norm(uv - self.ann['target_pixels'][3 if ep == 353 else 4], axis=1).mean())
        elif item['edge']:
            points = np.array(item['edge'])
            line = uv[1] - uv[0]
            row['goal_error_px'] = float(np.abs(line[0] * (points[:, 1] - uv[0, 1]) - line[1] * (points[:, 0] - uv[0, 0])).mean() / np.linalg.norm(line))
        if 'goal_error_px' in row:
            loss += 2 * row['goal_error_px'] / 10
        floor, overlap = self.floor_and_block(e, ep)
        row['floor_mm'], row['block_overlap_mm'] = floor, overlap
        loss += 10 * max(floor - .8, 0)**2 + 2 * max(overlap - 1, 0)**2
        row['loss'] = loss
        return row

    def reconstruct_top(self):
        results = []
        for item in self.items:
            c = item['case']
            if c['stage'] == 'initial':
                continue
            base = copy.deepcopy(c['blocks']['red'])
            def apply(delta):
                block = copy.deepcopy(base)
                block['position'][0] += delta[0] / 1000
                block['position'][1] += delta[1] / 1000
                block['yaw_rad'] += np.deg2rad(delta[2])
                item['blocks']['red'] = block
            def objective(delta):
                apply(delta)
                e = self.setup(item, np.zeros(12))
                s = self.seg(e, 'top', 2)
                b = (s[..., 0] == e.id('geom', 'block_red_geom')) & (s[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
                a = item['masks']['top', 'red', 2]
                iou = (a & b).sum() / max((a | b).sum(), 1)
                return float(boundary_distance(a, b) * 2 / 4 + 2 * (1 - iou) + .03 * np.sum((np.array(delta) / [5, 5, 10])**2))
            before = objective(np.zeros(3))
            res = minimize(objective, np.zeros(3), method='Powell', bounds=[(-12, 12), (-12, 12), (-20, 20)], options={'maxfev':220, 'xtol':.03, 'ftol':.0001})
            chosen = res.x if res.fun < before else np.zeros(3)
            after = objective(chosen)
            row = {'episode':c['episode'], 'frame':c['frame'], 'delta_xy_mm_yaw_deg':chosen.tolist(), 'before':before, 'after':after, 'block':copy.deepcopy(item['blocks']['red']), 'fit_uses':'Top only, no wrist'}
            results.append(row)
            print('TOP', row['episode'], row['frame'], np.round(chosen, 3), round(before, 3), round(after, 3), flush=True)
        write('top_reconstruction.json', results)

    def export(self, delta):
        for ep in self.envs:
            folder = OUT / f'ep{ep}'
            folder.mkdir()
            cfg = copy.deepcopy(self.envs[ep].config)
            cfg['joint_offsets_deg'] = (np.array(cfg['joint_offsets_deg']) + delta[:5]).tolist()
            p, rot, fov = self.camera(ep, delta)
            cfg['cameras']['wrist'].update(position=p.tolist(), xyaxes=rot.as_matrix()[:, :2].T.ravel().tolist(), fovy=float(fov))
            cfg['status'] = 'OFFLINE multiview candidate; static image fit, not validated physics or policy'
            tree = ET.parse(BASE / f'ep{ep}/scene.xml')
            cam = tree.find(".//camera[@name='wrist']")
            cam.attrib.pop('xyaxes', None)
            cam.set('pos', ' '.join(map(str, p)))
            cam.set('quat', ' '.join(map(str, rot.as_quat()[[3, 0, 1, 2]])))
            cam.set('fovy', str(fov))
            for i, joint in enumerate(['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']):
                for node, key in [(tree.find(f".//joint[@name='{joint}']"), 'range'), (tree.find(f".//actuator/*[@name='{joint}']"), 'ctrlrange')]:
                    node.set(key, ' '.join(map(str, np.fromstring(node.get(key), sep=' ') + np.deg2rad(delta[i]))))
            tree.write(folder / 'scene.xml', encoding='unicode')
            write(f'ep{ep}/config.json', cfg)
        write('cases.json', [dict(it['case'], blocks=it['blocks'], fit=it['fit'], split='fit' if it['fit'] else 'check') for it in self.items])

    def close(self):
        for r in self.renderers.values():
            r.close()
        for e in self.envs.values():
            e.close()


def summarize(rows):
    out = {}
    for split in ['fit', 'check', 'all']:
        selected = [r for r in rows if split == 'all' or r['split'] == split]
        keys = ['top_robot_boundary_px', 'top_red_boundary_px', 'wrist_robot_boundary_px', 'wrist_red_boundary_px', 'red_center_error_px', 'red_size_error_pct', 'goal_error_px', 'loss']
        out[split] = {key:float(np.mean([r[key] for r in selected if key in r])) for key in keys}
        out[split]['max_floor_mm'] = max(r['floor_mm'] for r in selected)
        out[split]['max_block_overlap_mm'] = max(r['block_overlap_mm'] for r in selected)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    files = [BASE / f'ep{ep}/{name}' for ep in [353, 372] for name in ['scene.xml', 'config.json']]
    hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    protocol = {'fit_poses':sorted(FIT), 'check':'Remaining six historical poses. ep372 release entirely withheld from NEW camera/joint optimization. Historical baseline used these episodes, so not independent unseen evaluation.', 'block_reconstruction':'All noninitial reference block XY/yaw fitted using Top only, including check-frame Top. No held-check wrist images or goal features used by optimizer. Thus check measures wrist/kinematic transfer, not unseen scene reconstruction.', 'fixed':'All block dimensions 4x4x2cm and center height10.1mm; no pitch/roll, no floating, no resizing. Top camera, board, base, jaw mapping, materials, friction, motor gains frozen.', 'variables':'Shared first5 joint-offset deltas, wrist-local XYZ translation/rotation and vertical FOV. Per-session existing camera baseline retained.', 'objective':'Stage-balanced silhouette boundaries and IoU of Top robot/red, wrist finger/red; initial goal corners and release goal edge; CAD floor and block penetration penalty. Bounds fixed before fitting.', 'limits':'Approximate HSV masks/manual corners; image fit is not unique physical calibration. No policy or real robot test. Floor metric samples CAD vertices, not complete contact validation.'}
    write('protocol.json', protocol)
    ex = Experiment()
    try:
        zeros = np.zeros(12)
        before = [ex.measure(it, zeros, original=True, scale=2) for it in ex.items]
        write('before.json', before)
        ex.reconstruct_top()
        top_only = [ex.measure(it, zeros, scale=2) for it in ex.items]
        write('top_only.json', top_only)
        best = [np.inf, zeros.copy()]
        calls, last = 0, time.monotonic()
        def objective(x):
            nonlocal calls, last
            rows = [ex.measure(it, x) for it in ex.items if it['fit']]
            stage = [np.mean([r['loss'] for r in rows if r['stage'] == name]) for name in ['initial', 'pickup', 'release']]
            score = float(np.mean(stage) + .02*np.mean((x[:5]/3)**2) + .01*np.mean((x[5:]/8)**2))
            calls += 1
            if score < best[0]:
                best[:] = [score, np.array(x).copy()]
            if time.monotonic() - last > 15:
                write('progress.json', {'calls':calls, 'best_loss':best[0], 'delta':best[1].tolist()})
                print('FIT', calls, round(best[0], 5), best[1].round(3).tolist(), flush=True)
                last = time.monotonic()
            return score
        start = objective(zeros)
        result = minimize(objective, zeros, method='Powell', bounds=BOUNDS, options={'maxfev':1200, 'maxiter':12, 'xtol':.015, 'ftol':.0003})
        delta = best[1]
        after = [ex.measure(it, delta, scale=2) for it in ex.items]
        write('after.json', after)
        write('fit.json', {'calls':calls, 'before_loss':start, 'best_loss':best[0], 'delta':delta.tolist(), 'optimizer_message':str(result.message)})
        summary = {'before':summarize(before), 'top_only':summarize(top_only), 'after':summarize(after)}
        write('summary.json', summary)
        ex.export(delta)
        # Freeze the pre-existing photometric response, identical for every candidate.
        profile = read(BASE / 'wrist_response.json')
        yy, xx = np.mgrid[:480, :640]
        xx, yy = (xx-320)/320, (yy-240)/240
        basis = np.stack([np.ones_like(xx), xx, yy, xx*xx, xx*yy, yy*yy], -1)
        gain = np.clip(np.exp(basis @ np.array(profile['gain_log_polynomial_RGB'])), *profile['gain_clip'])
        lut = np.array(profile['RGB_LUT'])
        for it in ex.items:
            c = it['case']
            prefix = f'ep{c["episode"]}_f{c["frame"]}'
            for cam in ['top', 'wrist']:
                for name, x, original in [('before', zeros, True), ('top_only', zeros, False), ('after', delta, False)]:
                    e = ex.setup(it, x, original)
                    im = e.image(cam)
                    if cam == 'wrist':
                        im = np.clip(im * gain, 0, 255).astype('uint8')
                        im = np.stack([lut[im[..., k], k] for k in range(3)], -1)
                        im = np.clip(cv2.GaussianBlur(im.astype('float32'), (0, 0), profile['blur_sigma_px']), 0, 255).astype('uint8')
                    cv2.imwrite(str(OUT / f'{prefix}_{cam}_{name}.jpg'), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(OUT / f'{prefix}_{cam}_real.jpg'), cv2.cvtColor(it['real'][cam], cv2.COLOR_RGB2BGR))
        html = '<meta charset="utf-8"><title>다중 자세 동시 보정</title><style>body{background:#15171b;color:white;font-family:sans-serif}a{color:cyan}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}img{width:100%}header{position:sticky;top:0;background:#222;z-index:2;padding:12px}pre{white-space:pre-wrap}h2{scroll-margin-top:150px}</style><header><b>다중 자세 동시 보정 — 블록 4×4×2cm 고정</b><br>실제 화면 겹침 <input id="alpha" type="range" min="0" max="1" step=".01" value="0"><br>기본 설정 미적용. fit=이번 보정에 사용 / check=이번 관절·카메라 보정에 미사용. Top 블록 배치 추정에는 모든 장면의 Top 영상 사용.<br><a href="#ep372_f384">질문한 놓기 장면 바로 보기</a></header>'
        for it in ex.items:
            c = it['case']
            prefix = f'ep{c["episode"]}_f{c["frame"]}'
            html += f'<h2 id="{prefix}">{prefix} / {c["stage"]} / {"fit" if it["fit"] else "check"}</h2>'
            for cam in ['wrist', 'top']:
                html += f'<h3>{cam}</h3><div class="grid">'
                for mode, label in [('real', '실제'), ('before', '기존'), ('top_only', '블록 바닥 위치만'), ('after', '위치 + 관절·카메라 동시 보정')]:
                    html += f'<div>{label}<div style="position:relative"><img src="{prefix}_{cam}_{mode}.jpg">'
                    if mode != 'real':
                        html += f'<img class="overlay" style="position:absolute;left:0;top:0;opacity:0" src="{prefix}_{cam}_real.jpg">'
                    html += '</div></div>'
                html += '</div>'
        html += '<script>alpha.oninput=()=>document.querySelectorAll(".overlay").forEach(x=>x.style.opacity=alpha.value)</script><pre>' + json.dumps(summary, indent=2) + '</pre>'
        (OUT / 'index.html').write_text(html)
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in hashes.items())
        write('source_hashes.json', hashes)
        print('DONE', json.dumps(summary['after']['check']), flush=True)
    finally:
        ex.close()


if __name__ == '__main__':
    main()
