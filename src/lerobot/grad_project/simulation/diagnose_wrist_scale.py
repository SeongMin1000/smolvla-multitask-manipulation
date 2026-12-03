"""Counterfactual image-geometry tests; never edits deployed scene/configuration.

Fit red-block size in two late-release images, then check gripper, goal and Top
geometry in all 12 historical poses. These are diagnostic fits, not calibrated
physical parameters or independent unseen validation.
"""
import itertools
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from lerobot.grad_project.simulation.environment import SO101Environment

ROOT = Path('/home/eslab/lerobot')
BASE = ROOT / 'var/sim/joint_wrist_bundle_fixedmasks_20261113'
OUT = ROOT / 'var/sim/wrist_scale_diagnosis_20261115'


def read(path):
    return json.loads(path.read_text())


def finite_json(value):
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite_json(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def red_mask(rgb):
    h = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    a = (((h[..., 0] < 13) | (h[..., 0] > 162)) & (h[..., 1] > 40) & (h[..., 2] > 35))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(a.astype('uint8'))
    return labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])) if n > 1 else a


def rect(points):
    center, size, _ = cv2.minAreaRect(np.asarray(points, np.float32))
    return np.r_[center, sorted(size)]


def mask_rect(mask):
    y, x = np.where(mask)
    return rect(np.c_[x, y]) if len(x) > 2 else np.full(4, np.nan)


def boundary_distance(a, b):
    kernel = np.ones((3, 3), np.uint8)
    a, b = [cv2.morphologyEx(v.astype('uint8'), cv2.MORPH_GRADIENT, kernel).astype(bool) for v in [a, b]]
    if not a.any() or not b.any():
        return 480.0
    da, db = [cv2.distanceTransform((~v).astype('uint8'), cv2.DIST_L2, 3) for v in [a, b]]
    return float((da[b].mean() + db[a].mean()) / 2)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    cases = read(BASE / 'cases.json')
    annotations = read(ROOT / 'var/sim/wrist_pose_fov_20261112/annotations.json')
    edges = read(ROOT / 'var/sim/wrist_pose_fov_20261112/multiview/summary.json')['release_visible_edge_metrics']
    envs, bases, renderers, meshes = {}, {}, {}, {}
    for ep in [353, 372]:
        cfg = read(BASE / f'ep{ep}/config.json')
        e = SO101Environment(BASE / f'ep{ep}/scene.xml', cfg, render=False)
        # ID colours must not be blended by multisampling at silhouette edges.
        e.model.vis.quality.offsamples = 0
        e.renderer = mujoco.Renderer(e.model, 480, 640)
        envs[ep] = e
        cid = e.id('camera', 'wrist')
        bases[ep] = (e.model.cam_pos[cid].copy(), Rotation.from_quat(e.model.cam_quat[cid][[1, 2, 3, 0]]), float(e.model.cam_fovy[cid]))
        r = mujoco.Renderer(e.model, 480, 640)
        r.enable_segmentation_rendering()
        renderers[ep] = r
        meshes[ep] = []
        for name in ['wrist_roll_follower_so101_v1', 'moving_jaw_so101_v1']:
            g = next(g for g in range(e.model.ngeom) if e.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and e.model.geom_group[g] == 2 and mujoco.mj_id2name(e.model, mujoco.mjtObj.mjOBJ_MESH, int(e.model.geom_dataid[g])) == name)
            mid = e.model.geom_dataid[g]
            vertices = e.model.mesh_vert[e.model.mesh_vertadr[mid]:e.model.mesh_vertadr[mid] + e.model.mesh_vertnum[mid]].copy()
            meshes[ep].append((g, vertices))
    real, rectangles, finger_masks, top_masks = {}, {}, {}, {}
    for c in cases:
        ep, f = c['episode'], c['frame']
        for cam in ['top', 'wrist']:
            im = cv2.cvtColor(cv2.imread(str(BASE / f'ep{ep}_f{f}_real_{cam}.png')), cv2.COLOR_BGR2RGB)
            real[ep, f, cam] = im
        im = real[ep, f, 'wrist']
        rectangles[ep, f] = mask_rect(red_mask(im))
        h = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
        a = (h[..., 0] >= 112) & (h[..., 0] <= 146) & (h[..., 1] > 75) & (h[..., 2] > 35)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(a.astype('uint8'))
        if n > 1:
            a = labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        a[420:] = False
        a[:, 400:] = False
        finger_masks[ep, f] = a
        e, r = envs[ep], renderers[ep]
        e.reset(c['state'], c['blocks'])
        r.update_scene(e.data, camera='top')
        seg = r.render()
        robotids = np.where(np.all(np.isclose(e.model.geom_rgba[:, :3], e.config['materials']['robot'][:3]), axis=1))[0]
        region = cv2.dilate(np.isin(seg[..., 0], robotids).astype('uint8'), np.ones((41, 41), np.uint8)).astype(bool)
        h = cv2.cvtColor(real[ep, f, 'top'], cv2.COLOR_RGB2HSV)
        a = (h[..., 0] >= 115) & (h[..., 0] <= 151) & (h[..., 1] > 80) & (h[..., 2] > 35) & region
        a[:100] = False
        top_masks[ep, f] = (a, robotids)

    def setup(c, mode, x):
        e = envs[c['episode']]
        cid = e.id('camera', 'wrist')
        p, rotation, fov = bases[c['episode']]
        e.model.cam_pos[cid] = p
        e.model.cam_fovy[cid] = fov
        state = np.array(c['state'], dtype=float)
        if mode == 'fov':
            e.model.cam_fovy[cid] += x[0]
        elif mode == 'mount_depth':
            e.model.cam_pos[cid] = p + rotation.apply([0, 0, -x[0] / 1000])
        elif mode == 'joint_offsets':
            state[1:4] += x
        e.reset(state, c['blocks'])
        if mode == 'block_height_control':
            e.data.qpos[e.block_joints['red'] + 2] += x[0] / 1000
            mujoco.mj_forward(e.model, e.data)
        return e

    def project(e, points, camera='wrist'):
        cid = e.id('camera', camera)
        v = (np.array(points) - e.data.cam_xpos[cid]) @ e.data.cam_xmat[cid].reshape(3, 3)
        focal = 240 / np.tan(np.deg2rad(e.model.cam_fovy[cid]) / 2)
        return np.c_[320 + focal * v[:, 0] / -v[:, 2], 240 - focal * v[:, 1] / -v[:, 2]]

    def projected_red(e):
        gid = e.id('geom', 'block_red_geom')
        local = np.array(list(itertools.product([-1, 1], repeat=3))) * e.model.geom_size[gid]
        world = local @ e.data.geom_xmat[gid].reshape(3, 3).T + e.data.geom_xpos[gid]
        return rect(project(e, world))

    fit_cases = [c for c in cases if (c['episode'], c['frame']) in [(353, 356), (372, 384)]]
    candidates = {'baseline': []}
    fits = {}
    for mode, bounds in [('fov', [(-15, 10)]), ('mount_depth', [(-40, 40)]), ('joint_offsets', [(-12, 12)] * 3), ('block_height_control', [(-5, 40)])]:
        def objective(x):
            residual = []
            for c in fit_cases:
                e = setup(c, mode, x)
                pred = projected_red(e)
                target = rectangles[c['episode'], c['frame']]
                # The experiment deliberately challenges size alone. Position,
                # gripper and floor are independent diagnostic consequences.
                residual.extend(((pred[2:] - target[2:]) / target[2:]).tolist())
            penalty = .0001 * float(np.sum(np.array(x)**2)) if mode == 'joint_offsets' else 0
            return float(np.mean(np.square(residual)) + penalty)
        result = minimize(objective, np.zeros(len(bounds)), method='Powell', bounds=bounds, options={'maxfev':1800, 'xtol':.0005, 'ftol':1e-7})
        candidates[mode] = result.x.tolist()
        fits[mode] = {'parameters': result.x.tolist(), 'objective':float(result.fun), 'success':bool(result.success), 'message':str(result.message)}
        print(mode, fits[mode], flush=True)
    rows = []
    panels = []
    profile = read(BASE / 'wrist_response.json')
    yy, xx = np.mgrid[:480, :640]
    xx, yy = (xx-320)/320, (yy-240)/240
    basis = np.stack([np.ones_like(xx), xx, yy, xx*xx, xx*yy, yy*yy], -1)
    gain = np.clip(np.exp(basis @ np.array(profile['gain_log_polynomial_RGB'])), *profile['gain_clip'])
    lut = np.array(profile['RGB_LUT'])
    for c in cases:
        ep, f = c['episode'], c['frame']
        views = [real[ep, f, 'wrist']]
        for mode, x in candidates.items():
            e = setup(c, mode, x)
            m, d, r = e.model, e.data, renderers[ep]
            row = {'episode':ep, 'frame':f, 'stage':c['stage'], 'mode':mode, 'size_fit_pose': c in fit_cases}
            target = rectangles[ep, f]
            r.update_scene(d, camera='wrist')
            seg = r.render()
            blockmask = (seg[..., 0] == e.id('geom', 'block_red_geom')) & (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
            pr = mask_rect(blockmask)
            row.update(real_red_rect_px=target.tolist(), sim_visible_red_rect_px=pr.tolist(), sim_unoccluded_red_rect_px=projected_red(e).tolist(), red_size_error_pct=float(np.mean(np.abs(pr[2:] / target[2:] - 1))*100), red_center_error_px=float(np.linalg.norm(pr[:2]-target[:2])))
            finger = (seg[..., 0] == meshes[ep][0][0]) & (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
            finger[420:] = False
            finger[:, 400:] = False
            row['finger_boundary_px'] = boundary_distance(finger_masks[ep, f], finger)
            r.update_scene(d, camera='top')
            seg = r.render()
            a, robotids = top_masks[ep, f]
            robot = np.isin(seg[..., 0], robotids) & (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
            robot[:100] = False
            row['top_robot_boundary_px'] = boundary_distance(a, robot)
            uv = project(e, annotations['target_world'])
            if c['stage'] == 'initial':
                row['goal_error_px'] = float(np.linalg.norm(uv - np.array(annotations['target_pixels'][3 if ep == 353 else 4]), axis=1).mean())
            else:
                edge = next((a for a in edges if a['episode'] == ep and a['frame'] == f and a['valid']), None)
                if edge:
                    points = np.array(edge['points'])
                    line = uv[1] - uv[0]
                    row['goal_error_px'] = float(np.abs(line[0]*(points[:, 1]-uv[0, 1])-line[1]*(points[:, 0]-uv[0, 0])).mean()/np.linalg.norm(line))
            floor = []
            for g, vertices in meshes[ep]:
                w = vertices @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                valid = np.zeros(len(w), bool)
                for name in ['table_collision', 'table_collision_left', 'table_collision_right']:
                    t = e.id('geom', name)
                    valid |= np.all(abs(w[:, :2] - d.geom_xpos[t, :2]) <= m.geom_size[t, :2], axis=1)
                floor.append(float(max(-w[valid, 2].min(), 0)*1000) if valid.any() else 0.)
            cid = e.id('camera', 'wrist')
            red = d.geom_xpos[e.id('geom', 'block_red_geom')]
            row.update(floor_penetration_mm=max(floor), camera_xyz_m=d.cam_xpos[cid].tolist(), block_xyz_m=red.tolist(), camera_block_distance_mm=float(np.linalg.norm(red-d.cam_xpos[cid])*1000), fovy_deg=float(m.cam_fovy[cid]))
            rows.append(row)
            im = e.image('wrist')
            adjusted = np.clip(im*gain, 0, 255).astype('uint8')
            adjusted = np.stack([lut[adjusted[:, :, k], k] for k in range(3)], -1)
            im = np.clip(cv2.GaussianBlur(adjusted.astype('float32'), (0, 0), profile['blur_sigma_px']), 0, 255).astype('uint8')
            cv2.imwrite(str(OUT / f'ep{ep}_f{f}_{mode}.jpg'), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
            views.append(im)
        panels.append((ep, f, c['stage']))
        cv2.imwrite(str(OUT / f'ep{ep}_f{f}_real.jpg'), cv2.cvtColor(views[0], cv2.COLOR_RGB2BGR))
    summary = {}
    for mode in candidates:
        selected = [r for r in rows if r['mode'] == mode]
        summary[mode] = {
            'parameters': candidates[mode],
            'late_release_size_error_pct': float(np.mean([r['red_size_error_pct'] for r in selected if r['size_fit_pose']])),
            'late_release_center_error_px': float(np.mean([r['red_center_error_px'] for r in selected if r['size_fit_pose']])),
            'finger_boundary_px_all12': float(np.mean([r['finger_boundary_px'] for r in selected])),
            'top_robot_boundary_px_all12': float(np.mean([r['top_robot_boundary_px'] for r in selected])),
            'goal_error_px_available': float(np.mean([r['goal_error_px'] for r in selected if 'goal_error_px' in r])),
            'max_floor_penetration_mm': max(r['floor_penetration_mm'] for r in selected),
        }
    protocol = {'fit':'Size of red silhouette at ep353 f356 and ep372 f384 only; 12 historical poses checked. Existing calibration already saw these episodes; not unseen validation.', 'fixed':'4x4x2cm block size, block XY/yaw, Top camera, camera rotation, jaw conversion, photometry unchanged. Isolated in-memory modifications only. Rendering multisampling disabled for reliable ID masks in all diagnostic variants.', 'parameters':{'fov':'vertical FOV delta deg', 'mount_depth':'camera local optical forward translation mm', 'joint_offsets':'shoulder_lift, elbow_flex, wrist_flex delta deg', 'block_height_control':'red block upward translation mm; deliberately nonphysical floor-resting control, NOT a fix'}, 'limits':'Actual 3D camera/block position unknown. Red HSV masks and existing manually annotated goal corners approximate. Projected full box used during size fit, occlusion-aware rendered visible box used for reporting. Joint offsets restricted to 3 pitch axes; not exhaustive geometry or lens-distortion calibration. Larger real pixel size alone does not prove a camera distance error. Null red metrics mean block not visible.'}
    for filename, value in [('results.json',rows), ('summary.json',summary), ('fits.json',fits), ('protocol.json',protocol)]:
        (OUT / filename).write_text(json.dumps(finite_json(value), indent=2, allow_nan=False))
    names = {'real':'실제', 'baseline':'현재', 'fov':'화각만', 'mount_depth':'카메라 앞으로', 'joint_offsets':'관절 보정만', 'block_height_control':'블록 높이 가정 검사'}
    html = '<meta charset="utf-8"><title>손목 블록 크기 원인 검사</title><style>body{background:#15171b;color:white;font-family:sans-serif}section{margin:30px 0}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}img{width:100%}pre{white-space:pre-wrap}label{display:block}</style><h1>손목 블록 크기 원인 검사</h1><p>진단용 가상 변경. 기본 설정 미적용. 마지막 놓기 두 장면의 빨강 크기만 맞춘 뒤 다른 요소가 망가지는지 비교.</p><p>블록 높이 후보는 바닥에서 띄우는 비물리적 대조군이며 보정안이 아닙니다.</p><label>실제 화면 겹침 <input id="alpha" type="range" min="0" max="1" step=".01" value="0"></label>'
    for ep, f, stage in panels:
        html += f'<section><h2>ep{ep} frame{f} {stage}</h2><div class="grid">'
        for mode, label in names.items():
            html += f'<div>{label}<div style="position:relative"><img src="ep{ep}_f{f}_{mode}.jpg">'
            if mode != 'real':
                html += f'<img class="overlay" style="position:absolute;left:0;top:0;opacity:0" src="ep{ep}_f{f}_real.jpg">'
            html += '</div></div>'
        html += '</div></section>'
    html += '<script>alpha.oninput=()=>document.querySelectorAll(".overlay").forEach(x=>x.style.opacity=alpha.value)</script><pre>' + json.dumps(summary, ensure_ascii=False, indent=2) + '</pre>'
    (OUT / 'index.html').write_text(html)
    for r in renderers.values():
        r.close()
    for e in envs.values():
        e.close()
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
